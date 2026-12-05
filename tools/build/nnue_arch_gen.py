# NNUE architecture header generator
#
#  NNUE評価関数のarchitecture headerを動的に生成するPythonで書かれたスクリプト。
# 

import argparse
import os
import subprocess
import sys

from nnue_arch_common import (
    NNUE_FEATURES,
    SfnnBucketError,
    parse_sfnn_buckets,
    sfnn_hidden1_output_dims,
    strip_nnue_arch_prefixes,
)

def dedent4(text: str) -> str:
    # 各行の先頭4文字（スペース4つ）を削除して結合し直す
    # 行が4文字未満、あるいはスペースでない場合を考慮して lstrip でも可
    return "\n".join(line[4:] if line.startswith("    ") else line 
                        for line in text.strip("\n").splitlines())


print("NNUE architecture header generator by yaneurao V1.03 , 2026/07/20")

parser = argparse.ArgumentParser(description="NNUEのarchitecture headerを生成する。")
parser.add_argument('arch', type=str, nargs='?', default="halfkp_256x2-32-32", help="architectureを指定する。例) halfkp_1024x2-8-64, YANEURAOU_ENGINE_NNUE_HALFKP_1024X2_16_32とか")
parser.add_argument('out_dir', type=str, nargs='?', default=None, help="出力先のフォルダを指定する。省略時はsource/nnue/architectures。")
parser.add_argument('--write-dummy-nn', type=str, default="", help="指定pathに、このarchitecture用のdummy nn.binを生成する。")
parser.add_argument('--dummy-mode', type=str, choices=("random-small", "zero"), default="random-small", help="dummy nn.binの初期化方式。デフォルトはrandom-small。")
parser.add_argument('--dummy-seed', type=int, default=20260722, help="random-small用の乱数seed。")

args = parser.parse_args()

arch    : str = args.arch
# 生成ヘッダーはスクリプトの配置場所ではなく、従来どおりarchitectureフォルダへ出力する。
default_out_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "source", "nnue", "architectures"))
out_dir : str = args.out_dir or default_out_dir
dummy_nn_path : str = args.write_dummy_nn
original_arch : str = arch

# makefileで指定したエディション名そのままかも知れないので削除。
arch = strip_nnue_arch_prefixes(arch)

arch_upper_for_validation = arch.replace('-', '_').upper()
if "SFNNWOP" in arch_upper_for_validation:
    print("Error! : SFNNWOP architecture names are no longer supported. Use SFNN_... without suffix, or SFNN_..._k3k3 / SFNN_..._king3_by_king3.")
    raise SystemExit(1)

if "LS9" in arch_upper_for_validation.split('_'):
    print("Error! : ls9 is no longer supported. Use no suffix, hand4/16/64/64z/256/1024, k3k3, k3k3z, k9k9, k9k9z, k13k13z, k21k21, k29k29, or their long names.")
    raise SystemExit(1)

# 出力ファイル名
filename = arch + ".h"

# 出力file path
out_path = os.path.join(out_dir, filename)

print(f"output file path  : {out_path}")

# 大文字化して、'-'を'_'に置換したアーキテクチャ名
arch   = arch.replace('-','_')
arch   = arch.upper()

print(f"architecture name : {arch}")

arches = arch.split('_')
if len(arches) <= 3 :
    # アーキテクチャ名は、アンダースコアは3つ以上ないと駄目。
    print("Error! : architecture name must be like halfkp_256x2-32-32 or kp_256x2-32-32 halfkpvm_256x2_32_32")
    raise SystemExit(1)

# 📝 SFNN_halfkahm2_1536_15_32_k3k3のように指定されていれば、SFNNのheaderを生成する。
#     SFNN_ka2_3072_7_64_c1024_s256x8_k3k3 のように、cN_sMxG を置くと
#     fc_0を common N + shard M x G に分割する。
#     SFNN_halfka2_1024_7_64 のようにsuffixを省略すると、単一LayerStackになる。
#     SFNN_halfka2_1024_7_64_hand64z のように、hand64zを指定すると
#     手番側/非手番側の手駒点を8段階ずつに分けた64 bucketを用いる。
#     hand4 / hand16 / hand64 / hand256 / hand1024も同様に、手番側/非手番側の手駒状態でbucketを用いる。
#     SFNN_halfka2_1024_7_64_k9k9 / k9k9z / k13k13z / k21k21 / k29k29 のように指定すると、
#     手番側/非手番側の玉位置でbucketを分ける。
#     SFNN_halfka2_1024_7_64_hand16_k3k3 / hand64z_k9k9 / hand64z_k13k13z / hand64z_k21k21 / hand64z_k29k29 のように、
#     hand bucketと複合できる。
#     SFNN_halfka2_1024_7_64_k3k3_progress8 のようにprogress2/3/4/8/16/32とも複合できる。
#     SFNN_halfka2_1024_7_64_progress8_l1decl のように l1decl を付けると、入玉宣言(27点法)の点数と枚数を
#     温度計の形にした32個の入力をfc_0に足す。
#     SFNN_halfka2_1024_7_64_progress8_l1kingpos のように l1kingpos を付けると、双方の玉の段と筋を
#     温度計の形にした24個の入力をfc_0に足す。
#     SFNN_halfka2_1024_7_64_k3k3_l1hand のように l1hand を付けると、双方の持ち駒の枚数を
#     温度計の形にした76個の入力をfc_0に足す。
#     SFNN_halfka2_1024_7_64_k3k3_l1progress8 のように l1progressN (N = 2,3,4,8,16,32) を付けると、
#     進行度をN区間に分けて温度計の形にしたN-1個の入力をfc_0に足す。(EvalDirに progress.bin が要る)
#     SFNN_halfka2_1024_7_64_k3k3_l1pawnfile のように l1pawnfile を付けると、筋ごとに双方の歩があるかを
#     18個の入力にしてfc_0に足す。
#     SFNN_halfka2_1024_7_64_k3k3_l1pawnrank のように l1pawnrank を付けると、筋ごとに双方の歩があるかと
#     その段 (温度計の形) を144個の入力にしてfc_0に足す。(l1pawnfile と一緒には使えない)
#     これらはいくつでも組み合わせられる。
#     (fc_0の入力は l1decl , l1kingpos , l1hand , l1progressN , l1pawnfile , l1pawnrank の順)
#     (nnue/network.cpp の l1x_bits_for_nnue() と nnue/architectures/sfnn_network.h を参照)
SFNN = False
layer_stack_name = ""
layer_stack_count = ""
layer_stack_hand_buckets = "1"
layer_stack_hand_bucket_type = "0"
layer_stack_king_buckets = "1"
layer_stack_king_bucket_type = "0"
layer_stack_progress_buckets = "1"
sfnn_group_count = "1"
sfnn_common_dims = "0"
sfnn_shard_dims = "0"
sfnn_common_shard = False
# fc_0に足す0/127の入力 (_l1decl : 32個 , _l1kingpos : 24個 , _l1hand : 76個 , _l1progressN : N-1個 ,
#                       _l1pawnfile : 18個 , _l1pawnrank : 144個)。
sfnn_l1decl = False
sfnn_l1pawnfile = False
sfnn_l1pawnrank = False
sfnn_l1kingpos = False
sfnn_l1hand = False
sfnn_l1progress = 0

def parse_sfnn_layer_stack_spec(layer_stack_spec):
    try:
        buckets = parse_sfnn_buckets(layer_stack_spec)
    except SfnnBucketError as error:
        if error.kind == "unknown":
            print(f"Error! : unknown SFNN layer stack token {error.token} in {layer_stack_spec}.")
            print("Error! : SFNN layer stack tokens are hand4/16/64/64z/256/1024, k3k3/k3k3z/k9k9/k9k9z/k13k13z/k21k21/k29k29, and progress2/3/4/8/16/32.")
        elif error.kind == "progress_value":
            print(f"Error! : progress bucket must be progress2/3/4/8/16/32 , got {error.token}.")
        else:
            print(f"Error! : duplicate SFNN {error.kind} bucket in {layer_stack_spec}.")
        raise SystemExit(1) from None

    return (buckets.canonical, str(buckets.layer_stacks), str(buckets.hand_buckets),
            str(buckets.hand_type), str(buckets.king_buckets), str(buckets.king_type),
            str(buckets.progress_buckets))


if arches[0].startswith("SFNN"):
    SFNN = True
    if len(arches) < 5:
        print("Error! : SFNN architecture name must be like SFNN_halfka2_1024_7_64, SFNN_halfkahm2_1536_15_32_k3k3, or SFNN_ka2_3072_7_64_c1024_s256x8_k3k3")
        raise SystemExit(1)

    layer_stack_start = 5
    if len(arches) > 5 and arches[5].startswith("C"):
        common_raw = arches[5][1:]
        if not common_raw.isdigit():
            print(f"Error! : SFNN common token must be like c0 or c1024 , got {arches[5]}.")
            raise SystemExit(1)
        if len(arches) <= 6 or not arches[6].startswith("S"):
            print("Error! : SFNN common+shard architecture requires shard token like s256x8.")
            raise SystemExit(1)
        shard_spec = arches[6][1:]
        shard_parts = shard_spec.split("X")
        if (len(shard_parts) != 2 or not shard_parts[0].isdigit()
                or not shard_parts[1].isdigit() or int(shard_parts[0]) <= 0
                or int(shard_parts[1]) <= 1):
            print(f"Error! : SFNN shard token must be like s256x8 , got {arches[6]}.")
            raise SystemExit(1)
        sfnn_common_dims = common_raw
        sfnn_shard_dims = shard_parts[0]
        sfnn_group_count = shard_parts[1]
        sfnn_common_shard = True
        layer_stack_start = 7
    layer_stack_tokens = arches[layer_stack_start:] if len(arches) > layer_stack_start else []
    if "EK" in layer_stack_tokens:
        print("Error! : SFNN ek token was removed. Use l1decl and/or l1kingpos (e.g. ..._l1decl_l1kingpos).")
        raise SystemExit(1)
    l1progress_tokens = [t for t in layer_stack_tokens if t.startswith("L1PROGRESS")]
    for l1x_token in ["L1DECL", "L1KINGPOS", "L1HAND", "L1PAWNFILE", "L1PAWNRANK"] + sorted(set(l1progress_tokens)):
        if l1x_token in layer_stack_tokens:
            if layer_stack_tokens.count(l1x_token) > 1:
                print(f"Error! : duplicate SFNN {l1x_token.lower()} token.")
                raise SystemExit(1)
            if sfnn_common_shard:
                print(f"Error! : SFNN {l1x_token.lower()} does not support common+shard fc_0.")
                raise SystemExit(1)
            layer_stack_tokens = [t for t in layer_stack_tokens if t != l1x_token]
            if l1x_token == "L1DECL":
                sfnn_l1decl = True
            elif l1x_token == "L1KINGPOS":
                sfnn_l1kingpos = True
            elif l1x_token == "L1HAND":
                sfnn_l1hand = True
            elif l1x_token == "L1PAWNFILE":
                sfnn_l1pawnfile = True
            elif l1x_token == "L1PAWNRANK":
                sfnn_l1pawnrank = True
            else:
                raw = l1x_token[len("L1PROGRESS"):]
                if raw not in ("2", "3", "4", "8", "16", "32"):
                    print(f"Error! : SFNN l1progressN must be l1progress2/3/4/8/16/32 , got {l1x_token.lower()}.")
                    raise SystemExit(1)
                if sfnn_l1progress:
                    print("Error! : duplicate SFNN l1progressN token.")
                    raise SystemExit(1)
                sfnn_l1progress = int(raw)
    if sfnn_l1pawnfile and sfnn_l1pawnrank:
        print("Error! : SFNN l1pawnfile and l1pawnrank cannot be used together (l1pawnrank includes l1pawnfile).")
        raise SystemExit(1)
    layer_stack_spec = "_".join(layer_stack_tokens)
    (layer_stack_name, layer_stack_count, layer_stack_hand_buckets,
        layer_stack_hand_bucket_type,
        layer_stack_king_buckets, layer_stack_king_bucket_type,
        layer_stack_progress_buckets) = parse_sfnn_layer_stack_spec(layer_stack_spec)

    arches = [arches[1], arches[2], arches[3], arches[4], layer_stack_count]

# ============================================================
#                        includes
# ============================================================

if SFNN:
    header = f"""
    // SFNN without PSQT architecture
    // PSQTを持たないSFNNの入力特徴量とネットワーク構造。

    #ifndef NNUE_{arch}_H_INCLUDED
    #define NNUE_{arch}_H_INCLUDED

    #include <string>
    """
else:
    header = f"""
    // Definition of input features and network structure used in NNUE evaluation function
    // NNUE評価関数で用いる入力特徴量とネットワーク構造の定義
    #ifndef NNUE_{arch}_H_INCLUDED
    #define NNUE_{arch}_H_INCLUDED
    """

# ============================================================
#                     input features
# ============================================================

# アーキテクチャ名のアンダースコアでsplitした1つ目は入力特徴量。
input_feature = arches[0].lower()

print(f"input feature     : {input_feature}")

header += f"""
    #include "../features/feature_set.h"
    """

# 特徴量ごとの違いは、読み込むヘッダーとFeatureSetの型だけにまとめる。
feature = NNUE_FEATURES.get(input_feature)
if feature is None:
    print(f"Error : input feature {input_feature} is not supported.")
    raise SystemExit(1)

feature_headers, feature_types = feature.headers, feature.cpp_types
for feature_header in feature_headers:
    header += f'#include "../features/{feature_header}"\n'
raw_features = f"""
        using RawFeatures = Features::FeatureSet<{feature_types}>;
    """

if SFNN:
    # Only common+shard architectures need this fc_0 implementation.
    # common+shard専用のfc_0は、その構成のヘッダーだけが読み込む。
    if sfnn_common_shard:
        header += '#include "../layers/affine_transform_common_shard_input_explicit.h"\n'
    header += """
    #include "sfnn_network.h"
    """
else:
    header += """
    #include "../layers/input_slice.h"
    #include "../layers/affine_transform.h"
    #include "../layers/affine_transform_sparse_input.h"
    #include "../layers/clipped_relu.h"
    """

header += """
    namespace YaneuraOu::Eval::NNUE {

    // Input features used in evaluation function
    // 評価関数で用いる入力特徴量
    """

header += raw_features

# ============================================================
#                     hidden layers
# ============================================================

# レイヤ情報
# 例えば、"256x2_32_32" ならば ["256x2","32","32"]のように分解される。
#   (SFNNで) "1536_15_32_k3k3" なら ["1536","15","32","9"]になる。
layers = arches[1:]
layers[0] = layers[0].lower()

if SFNN:
    if len(layers) != 4:
        print(f"Error : layers must be like 1536_15_32_k3k3 , layers = {layers}.")
        raise SystemExit(1)

    hidden1_dims = int(layers[1])
    try:
        hidden1_output_dims = sfnn_hidden1_output_dims(hidden1_dims)
    except ValueError:
        print(f"Error : SFNN H1 must be 8n with no shortcut, or 8n-1 with shortcut. H1={hidden1_dims}.")
        raise SystemExit(1)
    hidden1_uses_shortcut = hidden1_output_dims != hidden1_dims

    if not sfnn_group_count.isdigit():
        print(f"Error : SFNN group count must be an integer , group = {sfnn_group_count}.")
        raise SystemExit(1)

    if sfnn_common_shard:
        transformed_dims = int(layers[0])
        common_dims = int(sfnn_common_dims)
        shard_dims = int(sfnn_shard_dims)
        group_count = int(sfnn_group_count)
        if common_dims + shard_dims * group_count != transformed_dims:
            print(f"Error : common+shard SFNN requires common + shard * group == transformed dimensions. common={common_dims}, shard={shard_dims}, group={group_count}, dims={transformed_dims}.")
            raise SystemExit(1)
        if hidden1_output_dims % group_count != 0:
            print(f"Error : common+shard SFNN requires fc0 output dimensions divisible by group count. fc0_output={hidden1_output_dims}, group={group_count}.")
            raise SystemExit(1)
        if common_dims % 64 != 0:
            print(f"Error : common+shard SFNN requires common dimensions to be a multiple of 64. common={common_dims}.")
            raise SystemExit(1)
        if shard_dims % 64 != 0:
            print(f"Error : common+shard SFNN requires shard dimensions to be a multiple of 64. shard={shard_dims}.")
            raise SystemExit(1)

    print(f"layers feature    : {layers}")

    small_sfnn_ft_macro = ""
    if int(layers[0]) < 128:
        small_sfnn_ft_macro = """
        // 小幅SFNN専用。従来幅のSFNNでは定義せず、既存の高速経路をそのまま使う。
        #define NNUE_SMALL_SFNN_FT
        """

    header += f"""
        // Number of input feature dimensions after conversion
        // 変換後の入力特徴量の次元数
        constexpr IndexType kTransformedFeatureDimensions = {layers[0]};

        {small_sfnn_ft_macro}

        // Number of networks stored in the evaluation file
        constexpr int LayerStacks = {layers[3]};

        #define NNUE_SFNN_HAND_BUCKETS {layer_stack_hand_buckets}
        #define NNUE_SFNN_HAND_BUCKET_TYPE {layer_stack_hand_bucket_type}
        #define NNUE_SFNN_KING_BUCKETS {layer_stack_king_buckets}
        #define NNUE_SFNN_KING_BUCKET_TYPE {layer_stack_king_bucket_type}
        #define NNUE_SFNN_PROGRESS_BUCKETS {layer_stack_progress_buckets}

        // Number of groups for the first affine layer of SFNN.
        // common+shard fc_0でのみ2以上になる。
        constexpr IndexType kHidden1GroupCount = {sfnn_group_count};

        // common+shard fc_0 settings. kHidden1ShardDimensions is per shard.
        constexpr bool kHidden1UsesCommonShard = {"true" if sfnn_common_shard else "false"};
        constexpr IndexType kHidden1CommonDimensions = {sfnn_common_dims};
        constexpr IndexType kHidden1ShardDimensions = {sfnn_shard_dims};

        // 各層の次元数
        constexpr IndexType kInputDims   = kTransformedFeatureDimensions;
        constexpr IndexType kHidden1Dims = {layers[1]};
        constexpr bool kUseShortcut = {"true" if hidden1_uses_shortcut else "false"};
        constexpr IndexType kHidden1OutputDims = kHidden1Dims + (kUseShortcut ? 1 : 0);
        constexpr IndexType kHidden2Dims = {layers[2]};
        // fc_0に足すl1xの入力 (bit0 : _l1decl , bit1 : _l1kingpos , bit2 : _l1hand , bit3 : _l1progressN ,
        //                      bit4 : _l1pawnfile , bit5 : _l1pawnrank , bit8..15 : _l1progressN の N)。sfnn_network.h を参照。
        constexpr u32 kL1xSpec = {(1 if sfnn_l1decl else 0) | (2 if sfnn_l1kingpos else 0) | (4 if sfnn_l1hand else 0) | ((8 | (sfnn_l1progress << 8)) if sfnn_l1progress else 0) | (16 if sfnn_l1pawnfile else 0) | (32 if sfnn_l1pawnrank else 0)}u;
        {"#define NNUE_SFNN_L1X" if (sfnn_l1decl or sfnn_l1kingpos or sfnn_l1hand or sfnn_l1progress or sfnn_l1pawnfile or sfnn_l1pawnrank) else ""}
        {"#define NNUE_SFNN_L1PAWNFILE" if sfnn_l1pawnfile else ""}
        {"#define NNUE_SFNN_L1PAWNRANK" if sfnn_l1pawnrank else ""}
        {"#define NNUE_SFNN_L1DECL" if sfnn_l1decl else ""}
        {"#define NNUE_SFNN_L1KINGPOS" if sfnn_l1kingpos else ""}
        {"#define NNUE_SFNN_L1HAND" if sfnn_l1hand else ""}
        {f"#define NNUE_SFNN_L1PROGRESS_BUCKETS {sfnn_l1progress}" if sfnn_l1progress else ""}
        // 進行度 (progress.bin) を使うか。(LayerStackの progressN か _l1progressN があるとき)
        {"#define NNUE_SFNN_USES_PROGRESS" if (sfnn_l1progress or str(layer_stack_progress_buckets) != "1") else ""}
    """

else:

    if len(layers) != 3 or len(layers[0].split('x')) != 2:
        print(f"Error : layers must be like 256x2-32-32 , layers = {layers}.")
        raise SystemExit(1)

    first_layer = layers[0].split('x')

    print(f"layers feature    : {layers}")

    header += f"""
        // Number of input feature dimensions after conversion
        // 変換後の入力特徴量の次元数
        constexpr IndexType kTransformedFeatureDimensions = {first_layer[0]};

        namespace Layers {{

            // Define network structure
            // ネットワーク構造の定義
            using InputLayer = InputSlice<kTransformedFeatureDimensions * {first_layer[1]}>;
            using HiddenLayer1 = ClippedReLU<AffineTransformSparseInput<InputLayer, {layers[1]}>>;
            using HiddenLayer2 = ClippedReLU<AffineTransform<HiddenLayer1, {layers[2]}>>;
            using OutputLayer = AffineTransform<HiddenLayer2, 1>;

        }}  // namespace Layers
    """

# ============================================================
#                     output layer
# ============================================================

if SFNN:
    fc_0_type = "Layers::AffineTransformSparseInput<kInputDims, kHidden1OutputDims>"
    group_count = int(sfnn_group_count)
    if sfnn_common_shard:
        fc_0_type = "Layers::AffineTransformCommonShardInputExplicit<kInputDims, kHidden1OutputDims, kHidden1CommonDimensions, kHidden1ShardDimensions, kHidden1GroupCount>"
    group_input_dims = int(sfnn_shard_dims) if sfnn_common_shard else 0
    enable_common_shard_sfnn_accumulator_propagate = (
        sfnn_common_shard and group_count % 2 == 0 and group_input_dims % 64 == 0
    )
    sfnn_accumulator_propagate_macro = ""
    if enable_common_shard_sfnn_accumulator_propagate:
        sfnn_accumulator_propagate_macro = "#define NNUE_HAS_SFNN_ACCUMULATOR_PROPAGATE"

    if not sfnn_common_shard and hidden1_output_dims == 16 and int(layers[0]) % 128 == 0:
        sfnn_accumulator_propagate_macro += """
        #if defined(NNUE_SFNN_FUSED_FT)
        #define NNUE_HAS_SFNN_ACCUMULATOR_PROPAGATE
        #define NNUE_HAS_SFNN16_ACCUMULATOR_PROPAGATE
        #endif
        """

    structure_string = (
        "SFNN-1536"
        if input_feature == "halfkahm2"
        and layers == ["1536", "15", "32", "9"]
        and layer_stack_name == "K3K3"
        else arch
    )

    header += f"""
        {sfnn_accumulator_propagate_macro}

        using Fc0Layer = {fc_0_type};
        using NetworkBase = SfnnNetwork<Fc0Layer, kInputDims, kHidden1Dims, kHidden2Dims, kUseShortcut, kL1xSpec>;

        struct NetworkArchitecture : NetworkBase {{
            static std::string GetStructureString() {{
                return "{structure_string}";
            }}
        }};

    }} // namespace YaneuraOu::Eval::NNUE

    #endif // NNUE_{arch}_H_INCLUDED
    """

    # 💡 GetStructureString()で異なる文字列を返すと別のアーキテクチャとみなされてしまう。

else:
    header += f"""
        using NetworkArchitecture = Layers::OutputLayer;

    }} // namespace YaneuraOu::Eval::NNUE

    #endif // #ifndef NNUE_{arch}_H_INCLUDED
    """

if out_dir:
    os.makedirs(out_dir, exist_ok=True)

# Preserve the timestamp when the generated contents have not changed.
# 同じ構成での再ビルドを妨げないよう、内容が同じなら更新日時を維持する。
header_text = dedent4(header)
try:
    with open(out_path, "r", encoding="utf-8") as f:
        previous_header = f.read()
except FileNotFoundError:
    previous_header = None

if previous_header != header_text:
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(header_text)

print("..done!")

if dummy_nn_path:
    dummy_script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "nnue_dummy_gen.py")
    subprocess.run([
        sys.executable,
        dummy_script,
        original_arch,
        dummy_nn_path,
        "--dummy-mode",
        args.dummy_mode,
        "--dummy-seed",
        str(args.dummy_seed),
    ], check=True)
