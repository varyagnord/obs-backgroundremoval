#pragma once

#include <optional>
#include <sys/stat.h>

namespace ppmatting {
struct FileStamp {
    dev_t device;
    ino_t inode;
    off_t size;
    time_t changed_seconds;
    long changed_nanoseconds;
    time_t written_seconds;
    long written_nanoseconds;

    bool operator==(const FileStamp &) const = default;
};

inline std::optional<FileStamp> file_stamp(const struct stat &info)
{
    if (!S_ISREG(info.st_mode))
        return std::nullopt;
    return FileStamp{info.st_dev, info.st_ino, info.st_size, info.st_ctim.tv_sec, info.st_ctim.tv_nsec,
                      info.st_mtim.tv_sec, info.st_mtim.tv_nsec};
}

inline std::optional<FileStamp> file_stamp(const char *path)
{
    struct stat info{};
    return ::stat(path, &info) == 0 ? file_stamp(info) : std::nullopt;
}

inline std::optional<FileStamp> file_stamp(int fd)
{
    struct stat info{};
    return ::fstat(fd, &info) == 0 ? file_stamp(info) : std::nullopt;
}
}
