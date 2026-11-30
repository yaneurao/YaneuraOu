#include <string>

#include "attacks.h"
#include "bitboard.h"
#include "engine.h"
#include "misc.h"
#include "extra/system_io.h"
#include "position.h"
#include "types.h"
#include "usi.h"

using namespace YaneuraOu;

namespace
{
	// ファイルの中身を出力する。
	void print_file(const std::string& path)
	{
		SystemIO::TextReader reader;
		if (reader.Open(path).is_not_ok())
			return;

		std::string line;
		while (reader.ReadLine(line).is_ok())
			sync_cout << line << sync_endl;
	}
}

// ----------------------------------------
//  main()
// ----------------------------------------

// C++のmain関数はグローバル名前空間に定義する必要がある。
int main(int argc, char* argv[])
{
	// CommandLineにはglobal objectがあるので、これに設定しておく。
	CommandLine::g.set_arg(argc, argv);

	// 📌 やねうら王ではMultiEngineを採用しており、
	//     このタイミングではエンジン名が確定しないから出力できない。

	// 起動時に説明書きを出力。(やねうら王独自拡張)
	print_file("startup_info.txt");

	// -- 全体的な初期化

	Bitboards::init();
	Attacks::init();
	Position::init();

    // ビルド対象のエンジンを生成し、共通のUSIループで動かす。
    auto engine = make_engine();
    auto usi = std::make_unique<USIEngine>();
    usi->set_engine(*engine);
    usi->enqueue_startup_commands(CommandLine::g);
#if defined(__EMSCRIPTEN__)
    // main()が戻った後もJSから利用できるよう、両インスタンスを保持する。
    wasm_keep_alive(std::move(engine), std::move(usi));
#else
    usi->loop();
#endif

	return 0;
}
