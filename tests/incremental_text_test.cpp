#include "homeengine/incremental_text.hpp"

#include <iostream>
#include <string>

int main() {
    const std::string replacement = "\xef\xbf\xbd";
    const std::string person = "\xf0\x9f\xa7\x91";
    const std::string completed = person + replacement;
    if (homeengine::complete_utf8_prefix(replacement) != 0 ||
        homeengine::complete_utf8_prefix(replacement + replacement) != 0 ||
        homeengine::complete_utf8_prefix(person + replacement) != person.size() ||
        homeengine::complete_utf8_prefix("prefix" + replacement) != 6 ||
        homeengine::complete_utf8_prefix(completed) != person.size()) {
        std::cerr << "INCREMENTAL_TEXT_TEST_STATUS: FAIL\n";
        return 1;
    }
    std::cout << "INCREMENTAL_TEXT_TEST_STATUS: PASS\n";
    return 0;
}
