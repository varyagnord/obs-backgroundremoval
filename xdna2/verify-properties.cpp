#include <obs.h>
#include <cstdio>
#include <cstring>

int main(int argc, char **argv)
{
    if (argc != 3 || !obs_startup("ru-RU", nullptr, nullptr))
        return 1;
    obs_module_t *module = nullptr;
    if (obs_open_module(&module, argv[1], argv[2]) != MODULE_SUCCESS || !obs_init_module(module)) {
        obs_shutdown();
        return 2;
    }
    auto *properties = obs_get_source_properties("ppmatting_xdna_filter");
    if (!properties) {
        obs_shutdown();
        return 3;
    }
    auto *device = obs_properties_get(properties, "device");
    bool have_gpu = false, have_npu = false, have_cpu = false;
    if (device && obs_property_get_type(device) == OBS_PROPERTY_LIST) {
        for (size_t i = 0; i < obs_property_list_item_count(device); ++i) {
            const char *key = obs_property_list_item_string(device, i);
            std::printf("%s\t%s\n", key, obs_property_list_item_name(device, i));
            have_gpu |= std::strcmp(key, "gpu") == 0;
            have_npu |= std::strcmp(key, "npu") == 0;
            have_cpu |= std::strcmp(key, "cpu") == 0;
        }
    }
    obs_properties_destroy(properties);
    obs_shutdown();
    return (have_gpu && have_npu && have_cpu) ? 0 : 4;
}
