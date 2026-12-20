#!/usr/bin/env python3
"""
Idempotent patcher adding GeoTier-HotPin v2 (Direct Tier-1 GPU VRAM Pre-Warming)
on top of GeoTier-HotPin + GeoTier-IoUring + GeoTier-CacheConsensus.

How it works:
  Whenever LLAMA_MOE_HOTPIN_MANIFEST=/path/to/model.hotpin is set (and LLAMA_MOE_VRAM_HOTPIN!=0):
    1. On graceful shutdown (after download(g) syncs any in-graph device state):
       Saves the top CRF-scored Tier-1 GPU VRAM resident (layer, expert) pairs into
       `<manifest>.vram` (magic "GTHV" v1, ~12 bytes/expert -> < 100 KB even for 60 GiB VRAM!).
    2. On startup (right after reader + Tier-2 RAM manifest warm-load):
       Reads `<manifest>.vram`, validates layer count and expert count, populates
       g.lru.slot_map / key_of / crf / class lists for up to g.n_slots per non-borrowed group,
       and bulk-streams all expert tensors directly into Tier-1 GPU VRAM via reader->upload()
       (serving Tier-2 RAM hits via zero-copy PCIe DMA at 45 GB/s and cold hits via O_DIRECT NVMe!).
       Also handles weight/input scales (scale_banks) if present!

  Result: Token 1 of Turn 1 starts with FULL warm Tier-1 GPU VRAM (e.g., 60% hit rate on 96 GB
  Blackwell!) so GeoTier-TargetMass / CacheConsensus runs at peak warm speed from the very first token!

Controls:
  LLAMA_MOE_HOTPIN_MANIFEST : base path; Tier-1 VRAM manifest is automatically `<path>.vram`
  LLAMA_MOE_VRAM_HOTPIN     : 1|0 (default 1 when LLAMA_MOE_HOTPIN_MANIFEST is set)

Usage:
    python3 apply_geotier_vram_hotpin.py /path/to/llama.cpp
"""
from __future__ import annotations

import sys
from pathlib import Path


def replace_once(path: Path, old: str, new: str, guard: str | None = None) -> None:
    text = path.read_text(encoding="utf-8")
    if guard and guard in text:
        print(f"[skip] {path} already contains {guard!r}")
        return
    count = text.count(old)
    if count != 1:
        raise RuntimeError(f"Expected 1 occurrence in {path}, found {count} for:\n{old[:240]}")
    path.write_text(text.replace(old, new, 1), encoding="utf-8")
    print(f"[ok]   {path}")


METHODS_OLD = r"""    // the device that caches layer il
    ggml_backend_t backend(int32_t il) const {
        return devices[groups[layers[il].ig].id].backend;
    }"""

METHODS_NEW = r"""    // the device that caches layer il
    ggml_backend_t backend(int32_t il) const {
        return devices[groups[layers[il].ig].id].backend;
    }

    std::string vram_hotpin_path() const {
        if (const char * env_en = getenv("LLAMA_MOE_VRAM_HOTPIN")) {
            if (atoi(env_en) == 0) {
                return {};
            }
        }
        if (const char * env_hp = getenv("LLAMA_MOE_HOTPIN_MANIFEST")) {
            if (*env_hp != '\0') {
                return std::string(env_hp) + ".vram";
            }
        }
        return {};
    }

    void save_vram_hotpin_manifest() const {
        const std::string path = vram_hotpin_path();
        if (path.empty() || groups.empty()) {
            return;
        }
        struct vrec { int32_t il; int32_t expert; float crf; };
        std::vector<vrec> recs;
        for (const group & g : groups) {
            if (g.n_slots <= 0 || g.lru.n_filled <= 0) {
                continue;
            }
            for (int32_t s = 0; s < g.n_slots; ++s) {
                const int32_t key = g.lru.key_of[s];
                if (key < 0) {
                    continue;
                }
                const int32_t pil = g.lru.key_layer(key);
                const int32_t e   = g.lru.key_expert(key);
                if (pil < 0 || pil >= (int32_t) layers.size() || e < 0 || e >= g.lru.n_expert) {
                    continue;
                }
                const float sc = g.lru.crf[key];
                recs.push_back({ pil, e, sc > 1.0f ? sc : 1.0f });
            }
        }
        if (recs.empty()) {
            return;
        }
        std::sort(recs.begin(), recs.end(), [](const vrec & a, const vrec & b) {
            return a.crf > b.crf;
        });
        const std::string tmp = path + ".tmp";
        FILE * fp = fopen(tmp.c_str(), "wb");
        if (fp == nullptr) {
            return;
        }
        const char magic[4] = { 'G', 'T', 'H', 'V' };
        const uint32_t ver  = 1;
        const uint32_t nl   = (uint32_t) layers.size();
        const uint32_t ne   = (uint32_t) recs.size();
        fwrite(magic, 1, 4, fp);
        fwrite(&ver, sizeof(ver), 1, fp);
        fwrite(&nl, sizeof(nl), 1, fp);
        fwrite(&ne, sizeof(ne), 1, fp);
        for (const vrec & r : recs) {
            fwrite(&r.il, sizeof(int32_t), 1, fp);
            fwrite(&r.expert, sizeof(int32_t), 1, fp);
            fwrite(&r.crf, sizeof(float), 1, fp);
        }
        fclose(fp);
        rename(tmp.c_str(), path.c_str());
        LLAMA_LOG_INFO("geotier_vram_hotpin: saved %u Tier-1 GPU VRAM hot experts (top_crf=%.2f) -> %s\n",
            ne, recs[0].crf, path.c_str());
    }

    void warm_vram_from_hotpin_manifest() {
        const std::string path = vram_hotpin_path();
        if (path.empty() || groups.empty()) {
            return;
        }
        FILE * fp = fopen(path.c_str(), "rb");
        if (fp == nullptr) {
            return;
        }
        char magic[4] = {};
        uint32_t ver = 0, nl = 0, ne = 0;
        if (fread(magic, 1, 4, fp) != 4 || memcmp(magic, "GTHV", 4) != 0 ||
            fread(&ver, sizeof(ver), 1, fp) != 1 || ver != 1 ||
            fread(&nl, sizeof(nl), 1, fp) != 1 || nl != (uint32_t) layers.size() ||
            fread(&ne, sizeof(ne), 1, fp) != 1 || ne == 0) {
            fclose(fp);
            return;
        }
        struct vrec { int32_t il; int32_t expert; float crf; };
        std::vector<vrec> recs(ne);
        for (uint32_t i = 0; i < ne; ++i) {
            if (fread(&recs[i].il, sizeof(int32_t), 1, fp) != 1 ||
                fread(&recs[i].expert, sizeof(int32_t), 1, fp) != 1 ||
                fread(&recs[i].crf, sizeof(float), 1, fp) != 1) {
                recs.resize(i);
                break;
            }
        }
        fclose(fp);
        if (recs.empty()) {
            return;
        }

        const auto t0 = std::chrono::steady_clock::now();
        size_t total_slots_warmed = 0;
        size_t total_bytes_warmed = 0;

        // Group saved hot experts by cache group (only non-borrowed, allocated groups)
        std::vector<std::vector<vrec>> per_grp(groups.size());
        for (const vrec & r : recs) {
            if (r.il < 0 || r.il >= (int32_t) layers.size()) continue;
            const int32_t ig = layers[r.il].ig;
            if (ig < 0 || ig >= (int32_t) groups.size()) continue;
            const group & g = groups[ig];
            if (g.n_slots <= 0 || g.banks.empty() || g.banks[0] == nullptr || g.banks[0]->data == nullptr) continue;
            if (r.expert < 0 || r.expert >= g.lru.n_expert) continue;
            if ((int32_t) per_grp[ig].size() < g.n_slots) {
                per_grp[ig].push_back(r);
            }
        }

        for (size_t ig = 0; ig < groups.size(); ++ig) {
            if (per_grp[ig].empty()) continue;
            group & g = groups[ig];
            ggml_backend_t b = devices[g.id].backend;
            std::vector<moe_cache_reader::range> r_uploads;
            int32_t slot_cur = 0;

            for (const vrec & r : per_grp[ig]) {
                const layer & l = layers[r.il];
                const int32_t pil = l.phys_il >= 0 ? l.phys_il : r.il;
                if (pil < 0 || pil >= (int32_t) g.lru.slot_map.size() || g.lru.slot_map[pil] == nullptr) continue;
                if (g.lru.slot_map[pil][r.expert] < g.n_slots) continue; // skip duplicates
                const int32_t s = slot_cur++;
                if (s >= g.n_slots) break;

                const int32_t key = g.lru.make_key(pil, r.expert);
                const float sc = std::max(1.5f, r.crf);
                g.lru.slot_map[pil][r.expert] = s;
                g.lru.key_of[s]    = key;
                g.lru.crf[key]     = sc;
                g.lru.last_use[key] = 0;
                g.lru.move(s, moe_cache_lru::class_of_crf(sc));
                g.lru.n_filled = slot_cur;

                for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                    const ggml_tensor * w = l.experts[ip];
                    ggml_tensor * bank = g.banks[ip];
                    if (w == nullptr || w->data == nullptr || bank == nullptr) continue;
                    const size_t esz = w->nb[2];
                    const uint8_t * src_p = (const uint8_t *) w->data + (size_t) r.expert * esz;
                    if (reader && !pins.has(w)) {
                        r_uploads.push_back({ bank, (size_t) s * esz, src_p, esz });
                    } else {
                        ggml_backend_tensor_set_async(b, bank, src_p, (size_t) s * esz, esz);
                    }
                    total_bytes_warmed += esz;
                }
                // Copy per-expert scales if present
                for (size_t ip = 0; ip < g.scale_banks.size() && ip < l.scales.size(); ++ip) {
                    for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                        const int64_t rows = g.scale_rows[ip][k];
                        ggml_tensor * sc_dst = g.scale_banks[ip][k];
                        if (rows > 0 && sc_dst != nullptr && !l.scales[ip][k].empty()) {
                            const size_t rsz = (size_t) rows * sizeof(float);
                            ggml_backend_tensor_set_async(b, sc_dst, l.scales[ip][k].data() + (size_t) r.expert * (size_t) rows, (size_t) s * rsz, rsz);
                        }
                    }
                }
                total_slots_warmed++;
            }
            if (!r_uploads.empty()) {
                // Preserve decode-only telemetry counters separately from startup VRAM warm-load
                const size_t prev_bytes = reader->bytes;
                const size_t prev_hits  = reader->ram_cache.hits;
                const size_t prev_miss  = reader->ram_cache.misses;
                const size_t prev_hb    = reader->ram_cache.hit_bytes;
                const size_t prev_mb    = reader->ram_cache.miss_bytes;
                for (size_t off = 0; off < r_uploads.size(); off += 256) {
                    const size_t cnt = std::min<size_t>(256, r_uploads.size() - off);
                    std::vector<moe_cache_reader::range> chunk(r_uploads.begin() + off, r_uploads.begin() + off + cnt);
                    reader->upload(b, chunk);
                }
                reader->bytes                = prev_bytes;
                reader->ram_cache.hits       = prev_hits;
                reader->ram_cache.misses     = prev_miss;
                reader->ram_cache.hit_bytes  = prev_hb;
                reader->ram_cache.miss_bytes = prev_mb;
            }
            ggml_backend_synchronize(b);
            // If in-graph device mirror exists, mark host newer so input::set_input uploads warm slot_map
            if (g.dev.ok) {
                g.dev.dev_newer = false;
            }
        }
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        const double gib = total_bytes_warmed / 1024.0 / 1024.0 / 1024.0;
        const double gbps = ms > 0.0 ? gib / (ms / 1000.0) : 0.0;
        LLAMA_LOG_INFO("geotier_vram_hotpin: pre-warmed %zu Tier-1 GPU VRAM slots (%.2f GiB) from %s in %.1f ms (%.2f GiB/s)!\n",
            total_slots_warmed, gib, path.c_str(), ms, gbps);
    }"""


CALL_WARM_OLD = r"""                    if (reader->stages.empty()) {
                        reader.reset();
                    } else {
                        for (layer & l : layers) {
                            if (l.ig < 0) {
                                continue;
                            }
                            for (const ggml_tensor * w : l.experts) {
                                if (w == nullptr || w->data == nullptr || pins.has(w)) {
                                    continue;
                                }
                                const moe_cache_reader::file * f = reader->find((const uint8_t *) w->data, ggml_nbytes(w));
                                if (f != nullptr) {
                                    const uint32_t fidx = (uint32_t) (f - reader->files.data());
                                    const size_t base_offs = (size_t) ((const uint8_t *) w->data - f->addr);
                                    l.exp_locs.push_back({ fidx, base_offs, w->nb[2] });
                                }
                            }
                        }
                    }
                }
            }
        }
    }"""

CALL_WARM_NEW = r"""                    if (reader->stages.empty()) {
                        reader.reset();
                    } else {
                        for (layer & l : layers) {
                            if (l.ig < 0) {
                                continue;
                            }
                            for (const ggml_tensor * w : l.experts) {
                                if (w == nullptr || w->data == nullptr || pins.has(w)) {
                                    continue;
                                }
                                const moe_cache_reader::file * f = reader->find((const uint8_t *) w->data, ggml_nbytes(w));
                                if (f != nullptr) {
                                    const uint32_t fidx = (uint32_t) (f - reader->files.data());
                                    const size_t base_offs = (size_t) ((const uint8_t *) w->data - f->addr);
                                    l.exp_locs.push_back({ fidx, base_offs, w->nb[2] });
                                }
                            }
                        }
                    }
                }
            }
            warm_vram_from_hotpin_manifest();
        }
    }"""


CALL_SAVE_OLD = r"""        if (reader) {
            reader->save_hotpin_manifest();"""

CALL_SAVE_NEW = r"""        save_vram_hotpin_manifest();
        if (reader) {
            reader->save_hotpin_manifest();"""

BORROW_GUARD_OLD = r"""        for (size_t ig = 0; ig < groups.size(); ++ig) {
            const group & g = groups[ig];
            if (g.id == id && g.host && g.n_slots > 0 && g.layers.size() > 1 && !shared(g) && (igs < 0 || g.host_bytes > groups[igs].host_bytes)) {
                igs = (int32_t) ig;
            }
        }"""

BORROW_GUARD_NEW = r"""        for (size_t ig = 0; ig < groups.size(); ++ig) {
            const group & g = groups[ig];
            // GeoTier-HotPin v2: do not split a group already pre-warmed from a .vram manifest
            if (g.id == id && g.host && g.n_slots > 0 && g.lru.n_filled == 0 && !g.dev.dev_newer && g.layers.size() > 1 && !shared(g) && (igs < 0 || g.host_bytes > groups[igs].host_bytes)) {
                igs = (int32_t) ig;
            }
        }"""


def apply(repo: Path) -> None:
    cache_cpp = repo / "src/llama-moe-cache.cpp"
    replace_once(cache_cpp, METHODS_OLD, METHODS_NEW, guard="warm_vram_from_hotpin_manifest")
    replace_once(cache_cpp, CALL_WARM_OLD, CALL_WARM_NEW, guard="warm_vram_from_hotpin_manifest();")
    replace_once(cache_cpp, CALL_SAVE_OLD, CALL_SAVE_NEW, guard="save_vram_hotpin_manifest();")
    replace_once(cache_cpp, BORROW_GUARD_OLD, BORROW_GUARD_NEW, guard="GeoTier-HotPin v2: do not split")
    print("GeoTier-HotPin v2 (Direct Tier-1 GPU VRAM Pre-Warming) applied cleanly!")


if __name__ == "__main__":
    apply(Path(sys.argv[1]))
