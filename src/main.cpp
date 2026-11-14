#include <iostream>
#include <string_view>

int run_probe();

int main(int argc, char** argv) {
    if (argc == 2 && std::string_view(argv[1]) == "probe") {
        return run_probe();
    }

    std::cerr << "Usage: homeengine probe\n";
    return 2;
}
