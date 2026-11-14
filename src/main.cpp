#include <iostream>
#include <string_view>

int run_probe();
int run_p2p_benchmark();

int main(int argc, char** argv) {
    if (argc == 2 && std::string_view(argv[1]) == "probe") {
        return run_probe();
    }
    if (argc == 2 && std::string_view(argv[1]) == "bench-p2p") {
        return run_p2p_benchmark();
    }

    std::cerr << "Usage: homeengine <probe|bench-p2p>\n";
    return 2;
}
