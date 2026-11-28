// The colormaps that an image can take, by name: matplotlib's perceptually uniform plasma (plasma.js), viridis, magma
// and inferno, matplotlib's gnuplot2, and gray, 256 RGBA colors each. The colormap menu of a colorbar (colormap_menu.js)
// lists them in the order of COLORMAP_NAMES. The tables are matplotlib's, rounded to bytes. Also the categorical colors
// of the chosen signals, colorcet's glasbey_light.

import { PLASMA } from "./plasma.js";

const VIRIDIS_HEX = `
    440154 440256 450457 450559 46075a 46085c 460a5d 460b5e 470d60 470e61 471063 471164
    471365 481467 481668 481769 48186a 481a6c 481b6d 481c6e 481d6f 481f70 482071 482173
    482374 482475 482576 482677 482878 482979 472a7a 472c7a 472d7b 472e7c 472f7d 46307e
    46327e 46337f 463480 453581 453781 453882 443983 443a83 443b84 433d84 433e85 423f85
    424086 424186 414287 414487 404588 404688 3f4788 3f4889 3e4989 3e4a89 3e4c8a 3d4d8a
    3d4e8a 3c4f8a 3c508b 3b518b 3b528b 3a538b 3a548c 39558c 39568c 38588c 38598c 375a8c
    375b8d 365c8d 365d8d 355e8d 355f8d 34608d 34618d 33628d 33638d 32648e 32658e 31668e
    31678e 31688e 30698e 306a8e 2f6b8e 2f6c8e 2e6d8e 2e6e8e 2e6f8e 2d708e 2d718e 2c718e
    2c728e 2c738e 2b748e 2b758e 2a768e 2a778e 2a788e 29798e 297a8e 297b8e 287c8e 287d8e
    277e8e 277f8e 27808e 26818e 26828e 26828e 25838e 25848e 25858e 24868e 24878e 23888e
    23898e 238a8d 228b8d 228c8d 228d8d 218e8d 218f8d 21908d 21918c 20928c 20928c 20938c
    1f948c 1f958b 1f968b 1f978b 1f988b 1f998a 1f9a8a 1e9b8a 1e9c89 1e9d89 1f9e89 1f9f88
    1fa088 1fa188 1fa187 1fa287 20a386 20a486 21a585 21a685 22a785 22a884 23a983 24aa83
    25ab82 25ac82 26ad81 27ad81 28ae80 29af7f 2ab07f 2cb17e 2db27d 2eb37c 2fb47c 31b57b
    32b67a 34b679 35b779 37b878 38b977 3aba76 3bbb75 3dbc74 3fbc73 40bd72 42be71 44bf70
    46c06f 48c16e 4ac16d 4cc26c 4ec36b 50c46a 52c569 54c568 56c667 58c765 5ac864 5cc863
    5ec962 60ca60 63cb5f 65cb5e 67cc5c 69cd5b 6ccd5a 6ece58 70cf57 73d056 75d054 77d153
    7ad151 7cd250 7fd34e 81d34d 84d44b 86d549 89d548 8bd646 8ed645 90d743 93d741 95d840
    98d83e 9bd93c 9dd93b a0da39 a2da37 a5db36 a8db34 aadc32 addc30 b0dd2f b2dd2d b5de2b
    b8de29 bade28 bddf26 c0df25 c2df23 c5e021 c8e020 cae11f cde11d d0e11c d2e21b d5e21a
    d8e219 dae319 dde318 dfe318 e2e418 e5e419 e7e419 eae51a ece51b efe51c f1e51d f4e61e
    f6e620 f8e621 fbe723 fde725
`;

const MAGMA_HEX = `
    000004 010005 010106 010108 020109 02020b 02020d 03030f 030312 040414 050416 060518
    06051a 07061c 08071e 090720 0a0822 0b0924 0c0926 0d0a29 0e0b2b 100b2d 110c2f 120d31
    130d34 140e36 150e38 160f3b 180f3d 19103f 1a1042 1c1044 1d1147 1e1149 20114b 21114e
    221150 241253 251255 271258 29115a 2a115c 2c115f 2d1161 2f1163 311165 331067 341069
    36106b 38106c 390f6e 3b0f70 3d0f71 3f0f72 400f74 420f75 440f76 451077 471078 491078
    4a1079 4c117a 4e117b 4f127b 51127c 52137c 54137d 56147d 57157e 59157e 5a167e 5c167f
    5d177f 5f187f 601880 621980 641a80 651a80 671b80 681c81 6a1c81 6b1d81 6d1d81 6e1e81
    701f81 721f81 732081 752181 762181 782281 792282 7b2382 7c2382 7e2482 802582 812581
    832681 842681 862781 882781 892881 8b2981 8c2981 8e2a81 902a81 912b81 932b80 942c80
    962c80 982d80 992d80 9b2e7f 9c2e7f 9e2f7f a02f7f a1307e a3307e a5317e a6317d a8327d
    aa337d ab337c ad347c ae347b b0357b b2357b b3367a b5367a b73779 b83779 ba3878 bc3978
    bd3977 bf3a77 c03a76 c23b75 c43c75 c53c74 c73d73 c83e73 ca3e72 cc3f71 cd4071 cf4070
    d0416f d2426f d3436e d5446d d6456c d8456c d9466b db476a dc4869 de4968 df4a68 e04c67
    e24d66 e34e65 e44f64 e55064 e75263 e85362 e95462 ea5661 eb5760 ec5860 ed5a5f ee5b5e
    ef5d5e f05f5e f1605d f2625d f2645c f3655c f4675c f4695c f56b5c f66c5c f66e5c f7705c
    f7725c f8745c f8765c f9785d f9795d f97b5d fa7d5e fa7f5e fa815f fb835f fb8560 fb8761
    fc8961 fc8a62 fc8c63 fc8e64 fc9065 fd9266 fd9467 fd9668 fd9869 fd9a6a fd9b6b fe9d6c
    fe9f6d fea16e fea36f fea571 fea772 fea973 feaa74 feac76 feae77 feb078 feb27a feb47b
    feb67c feb77e feb97f febb81 febd82 febf84 fec185 fec287 fec488 fec68a fec88c feca8d
    fecc8f fecd90 fecf92 fed194 fed395 fed597 fed799 fed89a fdda9c fddc9e fddea0 fde0a1
    fde2a3 fde3a5 fde5a7 fde7a9 fde9aa fdebac fcecae fceeb0 fcf0b2 fcf2b4 fcf4b6 fcf6b8
    fcf7b9 fcf9bb fcfbbd fcfdbf
`;

const INFERNO_HEX = `
    000004 010005 010106 010108 02010a 02020c 02020e 030210 040312 040314 050417 060419
    07051b 08051d 09061f 0a0722 0b0724 0c0826 0d0829 0e092b 10092d 110a30 120a32 140b34
    150b37 160b39 180c3c 190c3e 1b0c41 1c0c43 1e0c45 1f0c48 210c4a 230c4c 240c4f 260c51
    280b53 290b55 2b0b57 2d0b59 2f0a5b 310a5c 320a5e 340a5f 360961 380962 390963 3b0964
    3d0965 3e0966 400a67 420a68 440a68 450a69 470b6a 490b6a 4a0c6b 4c0c6b 4d0d6c 4f0d6c
    510e6c 520e6d 540f6d 550f6d 57106e 59106e 5a116e 5c126e 5d126e 5f136e 61136e 62146e
    64156e 65156e 67166e 69166e 6a176e 6c186e 6d186e 6f196e 71196e 721a6e 741a6e 751b6e
    771c6d 781c6d 7a1d6d 7c1d6d 7d1e6d 7f1e6c 801f6c 82206c 84206b 85216b 87216b 88226a
    8a226a 8c2369 8d2369 8f2469 902568 922568 932667 952667 972766 982766 9a2865 9b2964
    9d2964 9f2a63 a02a63 a22b62 a32c61 a52c60 a62d60 a82e5f a92e5e ab2f5e ad305d ae305c
    b0315b b1325a b3325a b43359 b63458 b73557 b93556 ba3655 bc3754 bd3853 bf3952 c03a51
    c13a50 c33b4f c43c4e c63d4d c73e4c c83f4b ca404a cb4149 cc4248 ce4347 cf4446 d04545
    d24644 d34743 d44842 d54a41 d74b3f d84c3e d94d3d da4e3c db503b dd513a de5238 df5337
    e05536 e15635 e25734 e35933 e45a31 e55c30 e65d2f e75e2e e8602d e9612b ea632a eb6429
    eb6628 ec6726 ed6925 ee6a24 ef6c23 ef6e21 f06f20 f1711f f1731d f2741c f3761b f37819
    f47918 f57b17 f57d15 f67e14 f68013 f78212 f78410 f8850f f8870e f8890c f98b0b f98c0a
    f98e09 fa9008 fa9207 fa9407 fb9606 fb9706 fb9906 fb9b06 fb9d07 fc9f07 fca108 fca309
    fca50a fca60c fca80d fcaa0f fcac11 fcae12 fcb014 fcb216 fcb418 fbb61a fbb81d fbba1f
    fbbc21 fbbe23 fac026 fac228 fac42a fac62d f9c72f f9c932 f9cb35 f8cd37 f8cf3a f7d13d
    f7d340 f6d543 f6d746 f5d949 f5db4c f4dd4f f4df53 f4e156 f3e35a f3e55d f2e661 f2e865
    f2ea69 f1ec6d f1ed71 f1ef75 f1f179 f2f27d f2f482 f3f586 f3f68a f4f88e f5f992 f6fa96
    f8fb9a f9fc9d fafda1 fcffa4
`;

// matplotlib's gnuplot2, gnuplot's rgbformulae 30, 31, 32: black, blue, purple, orange, yellow and white
const GNUPLOT2_HEX = `
    000000 000004 000008 00000c 000010 000014 000018 00001c 000020 000024 000028 00002c
    000030 000034 000038 00003c 000040 000044 000048 00004c 000050 000054 000058 00005c
    000060 000064 000068 00006c 000070 000074 000078 00007c 000080 000084 000088 00008c
    000090 000094 000098 00009c 0000a0 0000a4 0000a8 0000ac 0000b0 0000b4 0000b8 0000bc
    0000c0 0000c4 0000c8 0000cc 0000d0 0000d4 0000d8 0000dc 0000e0 0000e4 0000e8 0000ec
    0000f0 0000f4 0000f8 0000fc 0100ff 0400ff 0700ff 0a00ff 0d00ff 1000ff 1400ff 1700ff
    1a00ff 1d00ff 2000ff 2300ff 2600ff 2900ff 2d00ff 3000ff 3300ff 3600ff 3900ff 3c00ff
    3f00ff 4200ff 4600ff 4900ff 4c00ff 4f00ff 5200ff 5500ff 5800ff 5b00ff 5f00ff 6200ff
    6500ff 6800ff 6b00ff 6e00ff 7100ff 7400ff 7800ff 7b00ff 7e00ff 8100ff 8400ff 8700ff
    8a02fd 8d04fb 9106f9 9408f7 970af5 9a0cf3 9d0ef1 a010ef a312ed a614eb aa16e9 ad18e7
    b01ae5 b31ce3 b61ee1 b920df bc22dd bf24db c326d9 c628d7 c92ad5 cc2cd3 cf2ed1 d230cf
    d532cd d834cb dc36c9 df38c7 e23ac5 e53cc3 e83ec1 eb40bf ee42bd f144bb f546b9 f848b7
    fb4ab5 fe4cb3 ff4eb1 ff50af ff52ad ff54ab ff56a9 ff58a7 ff5aa5 ff5ca3 ff5ea1 ff609f
    ff629d ff649b ff6699 ff6897 ff6a95 ff6c93 ff6e91 ff708f ff728d ff748b ff7689 ff7887
    ff7a85 ff7c83 ff7e81 ff807f ff827d ff847b ff8679 ff8877 ff8a75 ff8c73 ff8e71 ff906f
    ff926d ff946b ff9669 ff9867 ff9a65 ff9c63 ff9e61 ffa05f ffa25d ffa45b ffa659 ffa857
    ffaa55 ffac53 ffae51 ffb04f ffb24d ffb44b ffb649 ffb847 ffba45 ffbc43 ffbe41 ffc03f
    ffc23d ffc43b ffc639 ffc837 ffca35 ffcc33 ffce31 ffd02f ffd22d ffd42b ffd629 ffd827
    ffda25 ffdc23 ffde21 ffe01f ffe21d ffe41b ffe619 ffe817 ffea15 ffec13 ffee11 fff00f
    fff20d fff40b fff609 fff807 fffa05 fffc03 fffe01 ffff05 ffff11 ffff1e ffff2a ffff37
    ffff43 ffff50 ffff5c ffff69 ffff75 ffff82 ffff8e ffff9b ffffa7 ffffb4 ffffc0 ffffcd
    ffffda ffffe6 fffff3 ffffff
`;

// colorcet 3.2.1's glasbey_light (glasbey_bw_minc_20_minl_30): 256 categorical colors of a minimum lightness of 30 and
// a minimum chroma of 20, the glasbey colors for dark backgrounds
const GLASBEY_LIGHT_HEX = `
    d70000 028800 b600ff 06acc6 98ff00 ffa530 ff8fc8 79525f 00fecf b0a5ff 94ad84 9a6900
    376a62 d3008c fef590 c86f66 9ee3ff 00c946 a977ad b8bb02 f4c0b1 ff28fd f3ceff 009f7d
    ff6200 56652b 963f1f 91318f ff3465 a0e492 8d9bb2 829126 ae093f 78c7bb bc9258 e58fff
    72b9ff c6a5c1 ff9171 d3c37d bdeedb 6b8568 926e56 f9ff00 bac2e0 ad577d ffce03 ff4ab1
    c25703 5d8c90 c244bd 007540 ba6ffe 00d494 00ff76 49a251 cc9891 00ebee db7e01 f8758a
    b99600 c94248 00d0fa 765827 85d401 ecffd4 a77b88 dc72c9 cbe357 8bbf5e a1216b 865b89
    8abbd0 ffbad7 b7cfab 97414e 68ab00 fee1b2 ff3729 807a3e d7e8ff a795c6 7ea59b d183a4
    54823b e6a973 9cffff da5581 05b4aa ffabf6 d1afef da025e ac1b13 60b385 d542fd adab59
    fb9da7 b3723c f26a53 aed2d5 9bffc4 dbb333 ec02c3 9900c5 d0ff9e a65a4a 3c6d01 00857a
    959267 8adcb3 6d7400 aa5eca 07f000 814f3e d98152 ffc863 b8009f 99acde 914f00 8c4570
    4f6e52 ff8834 c78fce d5e29e b2826d 9dfb75 57de77 fa0087 a2cdff 14cbd2 118f55 d254a5
    00dfc3 a3842f 77975b bbab80 70a3b0 d6fbff e8023a d84722 ff83ed b73863 b7ce72 98626b
    8a7491 00a317 00f5a1 c091f2 8ae4d8 a44e95 6e5e00 8cc68e 95aa2b c773dd b43b01 d79a37
    dfadb7 009ba0 5a9000 97bca8 ad8da8 dad5ff 557d72 00bb69 ffc48e b900d4 e0d05b 639a7b
    c0eebc c2befe 80d3de e2857e faeb4e c06d83 cbff50 f072aa ed68ff 9947ae 6d6943 e35761
    dd662d 9ddb5d e29dd0 b97600 c6002d dfbdda 5ab6df ff5ada 38c2a1 9e6a8c adaac8 966330
    b65662 2c7f60 b2e400 eea591 95fee2 ff558e be6fa1 aa3c37 d9cf00 ab80ce a08052 e100e8
    c35c3e b53a85 8c7800 dbbc96 529e93 b0bd83 92b6b7 a75424 ffd5ef 79ae6b 5eb54c 80fb9b
    48ffef 989648 9488a7 32d500 6eea56 b7d4eb 705570 f2db8b abd5c2 7fcdf2 8abb00 65b7bb
    ffb600 c38286 cbab5f 657848 59e3ff df4ecd eaff79 bd66b9 c495a6 64c674 d19570 70cf4f
    ab6e66 9d61a5 00b800 e399b4 bd006c b3e9f0 cebfe4 77a343 856278 578f5c 9eb0c5 e830a0
    257c2a 826823 c0bc4e ddd3a5
`;

/** the RGBA bytes [256, 4] of a table of hex RGB colors */
function getColors(hex) {
    return Uint8Array.from(
        hex
            .trim()
            .split(/\s+/)
            .flatMap((color) => [...color.match(/../g).map((byte) => parseInt(byte, 16)), 255])
    );
}

// the colormaps by name, RGBA bytes [256, 4] each
export const COLORMAPS = {
    plasma: PLASMA,
    viridis: getColors(VIRIDIS_HEX),
    magma: getColors(MAGMA_HEX),
    inferno: getColors(INFERNO_HEX),
    gnuplot2: getColors(GNUPLOT2_HEX),
    gray: Uint8Array.from({ length: 1024 }, (_, i) => (i % 4 === 3 ? 255 : i >> 2)),
};
export const COLORMAP_NAMES = Object.keys(COLORMAPS);

// the categorical colors of colorcet's glasbey_light as CSS colors, for the chosen signals
export const GLASBEY_LIGHT = GLASBEY_LIGHT_HEX.trim()
    .split(/\s+/)
    .map((hex) => `#${hex}`);
