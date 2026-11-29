#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

extern "C" {
void *ppmatting_obs_open(const char *, const char *);
void *ppmatting_obs_open_shared(const char *, const char *, const int *);
void *ppmatting_obs_open_shared_pairs(const char *, const char *, const int *);
void ppmatting_obs_close(void *);
bool ppmatting_obs_run_rgba(void *, const uint8_t *, uint8_t *);
int ppmatting_obs_run_shared(void *, unsigned, int, uint8_t *);
int ppmatting_obs_shared_changed(void *, unsigned);
bool ppmatting_obs_attach_shared(void *, const int *);
bool ppmatting_obs_attach_shared_pairs(void *, const int *);
bool ppmatting_obs_detach_shared(void *, unsigned);
bool ppmatting_obs_supports_pair(const void *);
bool ppmatting_obs_enable_pair(void *);
bool ppmatting_obs_supports_triplet(const void *);
bool ppmatting_obs_enable_triplet(void *);
bool ppmatting_obs_run_shared_triplet(void *, const std::array<unsigned, 3> *,
                                     const std::array<uint8_t *, 3> *);
std::size_t ppmatting_obs_release_idle_pair(void *);
std::size_t ppmatting_obs_release_idle_triplet(void *);
bool ppmatting_obs_run_shared_pair(void *, unsigned, unsigned, uint8_t *, uint8_t *);
}
