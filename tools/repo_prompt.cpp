// Link with librdna_core.a. Only the read-only context may be truncated.
#include "chat.hpp"
#include <fstream>
#include <iostream>
#include <iterator>

int main(int argc, char **argv) {
    if (argc == 3 && std::string_view(argv[2]) == "--decode") {
        rdna::Tokenizer tok(argv[1]);
        uint32_t id;
        while (std::cin >> id) std::cout << tok.piece(id);
        return !std::cin.eof() || !std::cout;
    }
    if (argc != 5) {
        std::cerr << "usage: repo_prompt tokenizer.bin depth position ids.bin\n";
        return 2;
    }
    rdna::Tokenizer tok(argv[1]);
    const int depth = std::stoi(argv[2]), position = std::stoi(argv[3]);
    if (depth < 1024 || position < 0 || position > 100) return 2;
    std::string header, context, focus, task;
    for (auto *s : {&header, &context, &focus, &task})
        if (!std::getline(std::cin, *s, '\0')) return 2;
    const auto extra = tok.encode(context);
    rdna::ChatRequest options;
    options.reasoning_effort = "off";
    rdna::ChatMessage user{"user", ""};
    int pivot = 0;
    auto render = [&](int n, int pad = 0) {
        auto split = std::min(pivot, n);
        auto boundary = [&](int i) {
            return i == int(extra.size()) ||
                   (static_cast<unsigned char>(tok.piece(extra[i]).front()) & 0xc0) != 0x80;
        };
        while (split && !boundary(split)) --split;
        while (n && !boundary(n)) --n;
        auto ids = std::span(extra).first(n);
        user.content = header + tok.decode(ids.first(split)) + "\n" + focus +
                       "\n" + tok.decode(ids.subspan(split)) + "\n";
        while (pad-- > 0) user.content += " #";
        user.content += task;
        return rdna::tokenize_chat(tok, std::span(&user, 1), {}, options);
    };
    int n = depth - int(render(0).size());
    if (n < 0 || n > int(extra.size())) return 1;
    pivot = n * position / 100;
    for (int attempt = 0; attempt < 8; ++attempt) {
        auto ids = render(n);
        const int gap = depth - int(ids.size());
        if (gap > 0 && gap <= 8) {
            for (int pad = 1; pad <= gap; ++pad) {
                ids = render(n, pad);
                if (int(ids.size()) == depth) break;
            }
        }
        if (int(ids.size()) == depth) {
            std::ofstream out(argv[4], std::ios::binary);
            out.write(reinterpret_cast<const char *>(ids.data()), ids.size() * sizeof(uint32_t));
            out.close();
            std::cout << user.content;
            return !out || !std::cout;
        }
        n += attempt < 2 ? gap : -1;
        if (n < 0 || n > int(extra.size())) break;
    }
    std::cerr << "Could not fit repository context\n";
    return 1;
}
