#pragma once

#include <cstddef>
#include <string_view>

namespace homeengine {

// ByteLevel decoders can return U+FFFD while the current token prefix ends in
// an incomplete UTF-8 character. Keep that trailing replacement marker held;
// decoding the next token prefix may replace it with the completed character.
inline std::size_t complete_utf8_prefix(std::string_view text) {
    constexpr std::string_view replacement = "\xef\xbf\xbd";
    while (text.ends_with(replacement)) text.remove_suffix(replacement.size());

    std::size_t i = 0;
    while (i < text.size()) {
        const auto c = static_cast<unsigned char>(text[i]);
        const std::size_t length = c < 0x80 ? 1 : (c & 0xe0) == 0xc0 ? 2 :
                                   (c & 0xf0) == 0xe0 ? 3 : (c & 0xf8) == 0xf0 ? 4 : 1;
        if (i + length > text.size()) return i;
        bool valid = true;
        for (std::size_t j = 1; j < length; ++j)
            valid &= (static_cast<unsigned char>(text[i + j]) & 0xc0) == 0x80;
        i += valid ? length : 1;
    }
    return i;
}

}  // namespace homeengine
