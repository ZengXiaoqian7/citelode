| Experiment | Variant | Metric | Mean | Valid targets |
|---|---|---|---:|---:|
| E1-A | one_hop | Non-adjacent Recall@20 | 0.00030120481927710846 | 20 |
| E1-A | one_hop | Non-adjacent Recall@50 | 0.00030120481927710846 | 20 |
| E1-A | one_hop | Recall@20 | 0.04348440169351296 | 20 |
| E1-A | one_hop | Recall@50 | 0.08623464106835127 | 20 |
| E1-A | one_hop | nDCG@20 | 0.13180280596935998 | 20 |
| E1-A | raw_coupling | Non-adjacent Recall@20 | 0.0036472886351108175 | 20 |
| E1-A | raw_coupling | Non-adjacent Recall@50 | 0.013811156141498457 | 20 |
| E1-A | raw_coupling | Recall@20 | 0.03411349608080948 | 20 |
| E1-A | raw_coupling | Recall@50 | 0.08480112333541111 | 20 |
| E1-A | raw_coupling | nDCG@20 | 0.11231884768274274 | 20 |
| E1-A | deg_ppr_sum | Non-adjacent Recall@20 | 0.0031429872607167814 | 20 |
| E1-A | deg_ppr_sum | Non-adjacent Recall@50 | 0.007810789312239763 | 20 |
| E1-A | deg_ppr_sum | Recall@20 | 0.021762189944245947 | 20 |
| E1-A | deg_ppr_sum | Recall@50 | 0.07203166679922997 | 20 |
| E1-A | deg_ppr_sum | nDCG@20 | 0.07536291184419844 | 20 |
| E1-A | deg_ppr_sqrt | Non-adjacent Recall@20 | 0.0029857545563142657 | 20 |
| E1-A | deg_ppr_sqrt | Non-adjacent Recall@50 | 0.007810789312239763 | 20 |
| E1-A | deg_ppr_sqrt | Recall@20 | 0.02300697937831592 | 20 |
| E1-A | deg_ppr_sqrt | Recall@50 | 0.07226763145113245 | 20 |
| E1-A | deg_ppr_sqrt | nDCG@20 | 0.08549688840047706 | 20 |
| E1-A | deg_ppr_salton | Non-adjacent Recall@20 | 0.00614454424016816 | 20 |
| E1-A | deg_ppr_salton | Non-adjacent Recall@50 | 0.016672269233540267 | 20 |
| E1-A | deg_ppr_salton | Recall@20 | 0.045152577886954696 | 20 |
| E1-A | deg_ppr_salton | Recall@50 | 0.09784153766801017 | 20 |
| E1-A | deg_ppr_salton | nDCG@20 | 0.1524930101903516 | 20 |
| E1-A | ours_salton | Non-adjacent Recall@20 | 0.006065321137689244 | 20 |
| E1-A | ours_salton | Non-adjacent Recall@50 | 0.016709325200828788 | 20 |
| E1-A | ours_salton | Recall@20 | 0.04560323096036772 | 20 |
| E1-A | ours_salton | Recall@50 | 0.0989965383755125 | 20 |
| E1-A | ours_salton | nDCG@20 | 0.15437545156822002 | 20 |
| E1-A | pure_coupling_salton | Non-adjacent Recall@20 | 0.005933107528731449 | 20 |
| E1-A | pure_coupling_salton | Non-adjacent Recall@50 | 0.017903828372076148 | 20 |
| E1-A | pure_coupling_salton | Recall@20 | 0.04211018216457309 | 20 |
| E1-A | pure_coupling_salton | Recall@50 | 0.08830215380600805 | 20 |
| E1-A | pure_coupling_salton | nDCG@20 | 0.1342957027172515 | 20 |
| E1-B | flat_top3_seeds | Non-adjacent Recall@20 | 0.001853292291347508 | 20 |
| E1-B | flat_top3_seeds | Non-adjacent Recall@50 | 0.010401404922079442 | 20 |
| E1-B | flat_top3_seeds | Recall@20 | 0.046096498486565204 | 20 |
| E1-B | flat_top3_seeds | Recall@50 | 0.09997921334303826 | 20 |
| E1-B | flat_top3_seeds | nDCG@20 | 0.19005113944457114 | 20 |
| E1-B | cross_cluster_anchors | Non-adjacent Recall@20 | 0.0053498586913418595 | 20 |
| E1-B | cross_cluster_anchors | Non-adjacent Recall@50 | 0.01281010083661858 | 20 |
| E1-B | cross_cluster_anchors | Recall@20 | 0.03926929522398292 | 20 |
| E1-B | cross_cluster_anchors | Recall@50 | 0.08635548862981732 | 20 |
| E1-B | cross_cluster_anchors | nDCG@20 | 0.17883850701947185 | 20 |

Paired target Bootstrap 95% intervals (right minus left):

| Pair | Metric | Mean delta | 95% CI | Valid pairs |
|---|---|---:|---|---:|
| deg_ppr_salton → deg_ppr_sqrt | Non-adjacent Recall@20 | -0.0031587896838538945 | [-0.0077277537277537275, 0.0008981614612667011] | 20 |
| deg_ppr_salton → deg_ppr_sqrt | Non-adjacent Recall@50 | -0.008861479921300501 | [-0.01808709957644291, -0.0019495734257110502] | 20 |
| deg_ppr_salton → deg_ppr_sqrt | Recall@20 | -0.02214559850863878 | [-0.03410572972367534, -0.010991619444369827] | 20 |
| deg_ppr_salton → deg_ppr_sqrt | Recall@50 | -0.025573906216877725 | [-0.03834263405487662, -0.012978025083980669] | 20 |
| deg_ppr_salton → deg_ppr_sqrt | nDCG@20 | -0.06699612178987453 | [-0.10587554985767887, -0.03372617245698553] | 20 |
| deg_ppr_salton → deg_ppr_sum | Non-adjacent Recall@20 | -0.003001556979451379 | [-0.007656266432626033, 0.001010647173284709] | 20 |
| deg_ppr_salton → deg_ppr_sum | Non-adjacent Recall@50 | -0.008861479921300501 | [-0.01808709957644291, -0.0019495734257110502] | 20 |
| deg_ppr_salton → deg_ppr_sum | Recall@20 | -0.023390387942708757 | [-0.03520800795361814, -0.012679841028146446] | 20 |
| deg_ppr_salton → deg_ppr_sum | Recall@50 | -0.025809870868780203 | [-0.0415451289152098, -0.011389342308920717] | 20 |
| deg_ppr_salton → deg_ppr_sum | nDCG@20 | -0.07713009834615316 | [-0.11677924622108504, -0.041876202676611476] | 20 |
| deg_ppr_salton → one_hop | Non-adjacent Recall@20 | -0.0058433394208910515 | [-0.011662859258483179, -0.0011506232268905605] | 20 |
| deg_ppr_salton → one_hop | Non-adjacent Recall@50 | -0.016371064414263156 | [-0.028512933059358578, -0.0065400176593329445] | 20 |
| deg_ppr_salton → one_hop | Recall@20 | -0.0016681761934417435 | [-0.019941421874181412, 0.01562064545155083] | 20 |
| deg_ppr_salton → one_hop | Recall@50 | -0.011606896599658904 | [-0.038818366769461515, 0.014159620028161592] | 20 |
| deg_ppr_salton → one_hop | nDCG@20 | -0.02069020422099161 | [-0.07651828441172065, 0.031207230560995402] | 20 |
| deg_ppr_salton → ours_salton | Non-adjacent Recall@20 | -7.922310247891645e-05 | [-0.00041208791208791214, 0.0001744186046511628] | 20 |
| deg_ppr_salton → ours_salton | Non-adjacent Recall@50 | 3.705596728852542e-05 | [-0.00041208791208791214, 0.0005232558139534884] | 20 |
| deg_ppr_salton → ours_salton | Recall@20 | 0.0004506530734130182 | [-0.003272736153566156, 0.004096477414394591] | 20 |
| deg_ppr_salton → ours_salton | Recall@50 | 0.0011550007075023256 | [-0.0031031981953611896, 0.0057065900658564254] | 20 |
| deg_ppr_salton → ours_salton | nDCG@20 | 0.001882441377868445 | [-0.012025184320955243, 0.01481579507926165] | 20 |
| deg_ppr_salton → pure_coupling_salton | Non-adjacent Recall@20 | -0.00021143671143671153 | [-0.003074074074074074, 0.002503052503052503] | 20 |
| deg_ppr_salton → pure_coupling_salton | Non-adjacent Recall@50 | 0.001231559138535883 | [-0.0002747252747252747, 0.0036416490486257938] | 20 |
| deg_ppr_salton → pure_coupling_salton | Recall@20 | -0.003042395722381609 | [-0.0067410882398814655, 0.0005808278016399855] | 20 |
| deg_ppr_salton → pure_coupling_salton | Recall@50 | -0.009539383862002128 | [-0.017854372878725426, -0.0026865562335513914] | 20 |
| deg_ppr_salton → pure_coupling_salton | nDCG@20 | -0.0181973074731001 | [-0.03239983913976189, -0.004205359818510167] | 20 |
| deg_ppr_salton → raw_coupling | Non-adjacent Recall@20 | -0.0024972556050573426 | [-0.007567722175523913, 0.0031788005844609617] | 20 |
| deg_ppr_salton → raw_coupling | Non-adjacent Recall@50 | -0.0028611130920418075 | [-0.008876010781671159, 0.0026441779132491973] | 20 |
| deg_ppr_salton → raw_coupling | Recall@20 | -0.011039081806145224 | [-0.02104639744442376, -0.0017347975012281733] | 20 |
| deg_ppr_salton → raw_coupling | Recall@50 | -0.013040414332599061 | [-0.02138794661931873, -0.004897223964001887] | 20 |
| deg_ppr_salton → raw_coupling | nDCG@20 | -0.04017416250760885 | [-0.07201081214501448, -0.010410872365372798] | 20 |
| deg_ppr_sqrt → deg_ppr_sum | Non-adjacent Recall@20 | 0.00015723270440251574 | [0.0, 0.0004716981132075472] | 20 |
| deg_ppr_sqrt → deg_ppr_sum | Non-adjacent Recall@50 | 0.0 | [0.0, 0.0] | 20 |
| deg_ppr_sqrt → deg_ppr_sum | Recall@20 | -0.0012447894340699747 | [-0.004149744444288143, 0.0015748380596280163] | 20 |
| deg_ppr_sqrt → deg_ppr_sum | Recall@50 | -0.00023596465190248023 | [-0.006823220575920361, 0.006170499580865596] | 20 |
| deg_ppr_sqrt → deg_ppr_sum | nDCG@20 | -0.010133976556278625 | [-0.02805380476488412, 0.007412019896173612] | 20 |
| deg_ppr_sqrt → one_hop | Non-adjacent Recall@20 | -0.002684549737037157 | [-0.005818940655533018, -0.00015391212864199243] | 20 |
| deg_ppr_sqrt → one_hop | Non-adjacent Recall@50 | -0.007509584492962655 | [-0.01262757247120231, -0.0026160612685959357] | 20 |
| deg_ppr_sqrt → one_hop | Recall@20 | 0.020477422315197037 | [0.004823211025816851, 0.036734870975311376] | 20 |
| deg_ppr_sqrt → one_hop | Recall@50 | 0.013967009617218818 | [-0.007109119152642514, 0.03676821103121937] | 20 |
| deg_ppr_sqrt → one_hop | nDCG@20 | 0.046305917568882915 | [0.0032116314172541257, 0.09182911555651055] | 20 |
| deg_ppr_sqrt → ours_salton | Non-adjacent Recall@20 | 0.0030795665813749783 | [-0.0010077655992677041, 0.0076128370540135245] | 20 |
| deg_ppr_sqrt → ours_salton | Non-adjacent Recall@50 | 0.008898535888589028 | [0.0018407692935994819, 0.018079384153830053] | 20 |
| deg_ppr_sqrt → ours_salton | Recall@20 | 0.0225962515820518 | [0.010341807455431788, 0.03572440228690229] | 20 |
| deg_ppr_sqrt → ours_salton | Recall@50 | 0.02672890692438005 | [0.013262482443812043, 0.04039197715301079] | 20 |
| deg_ppr_sqrt → ours_salton | nDCG@20 | 0.06887856316774298 | [0.028545778412303557, 0.11699957147145702] | 20 |
| deg_ppr_sqrt → pure_coupling_salton | Non-adjacent Recall@20 | 0.002947352972417183 | [-0.000323744882568412, 0.006689609615273217] | 20 |
| deg_ppr_sqrt → pure_coupling_salton | Non-adjacent Recall@50 | 0.010093039059836384 | [0.002157649912460556, 0.02046839049632477] | 20 |
| deg_ppr_sqrt → pure_coupling_salton | Recall@20 | 0.01910320278625717 | [0.008044488814171035, 0.029938130986588558] | 20 |
| deg_ppr_sqrt → pure_coupling_salton | Recall@50 | 0.016034522354875597 | [0.004592106731099516, 0.028508640961524022] | 20 |
| deg_ppr_sqrt → pure_coupling_salton | nDCG@20 | 0.04879881431677443 | [0.012678356698368186, 0.08723262232541408] | 20 |
| deg_ppr_sqrt → raw_coupling | Non-adjacent Recall@20 | 0.0006615340787965519 | [-0.0005788572559344054, 0.0027196382428940568] | 20 |
| deg_ppr_sqrt → raw_coupling | Non-adjacent Recall@50 | 0.006000366829258694 | [0.0011902064014512079, 0.0121010101010101] | 20 |
| deg_ppr_sqrt → raw_coupling | Recall@20 | 0.011106516702493557 | [0.001879188114405551, 0.02288886919881648] | 20 |
| deg_ppr_sqrt → raw_coupling | Recall@50 | 0.012533491884278661 | [0.0007442706128722569, 0.024721481624033054] | 20 |
| deg_ppr_sqrt → raw_coupling | nDCG@20 | 0.02682195928226568 | [-0.004112685255915842, 0.05938516773389352] | 20 |
| deg_ppr_sum → one_hop | Non-adjacent Recall@20 | -0.0028417824414396727 | [-0.005962278503112205, -0.0002868128683978108] | 20 |
| deg_ppr_sum → one_hop | Non-adjacent Recall@50 | -0.007509584492962655 | [-0.01262757247120231, -0.0026160612685959357] | 20 |
| deg_ppr_sum → one_hop | Recall@20 | 0.02172221174926701 | [0.005852712221895984, 0.03800586673270461] | 20 |
| deg_ppr_sum → one_hop | Recall@50 | 0.014202974269121298 | [-0.007006202481468718, 0.0374731976328657] | 20 |
| deg_ppr_sum → one_hop | nDCG@20 | 0.05643989412516154 | [0.013027183315779919, 0.10200128422612517] | 20 |
| deg_ppr_sum → ours_salton | Non-adjacent Recall@20 | 0.0029223338769724626 | [-0.001153336379938496, 0.0075189037952633955] | 20 |
| deg_ppr_sum → ours_salton | Non-adjacent Recall@50 | 0.008898535888589028 | [0.0018407692935994819, 0.018079384153830053] | 20 |
| deg_ppr_sum → ours_salton | Recall@20 | 0.023841041016121774 | [0.011882913937158622, 0.036972533903728254] | 20 |
| deg_ppr_sum → ours_salton | Recall@50 | 0.02696487157628253 | [0.011999463986647117, 0.043285421186236406] | 20 |
| deg_ppr_sum → ours_salton | nDCG@20 | 0.0790125397240216 | [0.03807861521730724, 0.12733657921313665] | 20 |
| deg_ppr_sum → pure_coupling_salton | Non-adjacent Recall@20 | 0.0027901202680146674 | [-0.0004336981370444394, 0.006534668405790188] | 20 |
| deg_ppr_sum → pure_coupling_salton | Non-adjacent Recall@50 | 0.010093039059836384 | [0.002157649912460556, 0.02046839049632477] | 20 |
| deg_ppr_sum → pure_coupling_salton | Recall@20 | 0.020347992220327148 | [0.00987821987960448, 0.031287013947313626] | 20 |
| deg_ppr_sum → pure_coupling_salton | Recall@50 | 0.016270487006778075 | [0.0023784589005755473, 0.031889191285789556] | 20 |
| deg_ppr_sum → pure_coupling_salton | nDCG@20 | 0.05893279087305305 | [0.02554643715716612, 0.09536790931939117] | 20 |
| deg_ppr_sum → raw_coupling | Non-adjacent Recall@20 | 0.0005043013743940362 | [-0.0010414354421013688, 0.002679738562091503] | 20 |
| deg_ppr_sum → raw_coupling | Non-adjacent Recall@50 | 0.006000366829258694 | [0.0011902064014512079, 0.0121010101010101] | 20 |
| deg_ppr_sum → raw_coupling | Recall@20 | 0.01235130613656353 | [0.0019215040907862154, 0.024716896210806222] | 20 |
| deg_ppr_sum → raw_coupling | Recall@50 | 0.012769456536181143 | [-0.002203554531929819, 0.027425253763568982] | 20 |
| deg_ppr_sum → raw_coupling | nDCG@20 | 0.0369559358385443 | [-0.0024273551144827293, 0.07385054862928349] | 20 |
| one_hop → ours_salton | Non-adjacent Recall@20 | 0.005764116318412136 | [0.0010120610773821275, 0.011539303046429052] | 20 |
| one_hop → ours_salton | Non-adjacent Recall@50 | 0.01640812038155168 | [0.006393861756064569, 0.02847738261641006] | 20 |
| one_hop → ours_salton | Recall@20 | 0.002118829266854762 | [-0.015829303306508048, 0.02159978680702283] | 20 |
| one_hop → ours_salton | Recall@50 | 0.012761897307161232 | [-0.014159391909299547, 0.041349090987248885] | 20 |
| one_hop → ours_salton | nDCG@20 | 0.022572645598860058 | [-0.034431770167253475, 0.08534017180268308] | 20 |
| one_hop → pure_coupling_salton | Non-adjacent Recall@20 | 0.00563190270945434 | [0.0009259259259259259, 0.01167414322259733] | 20 |
| one_hop → pure_coupling_salton | Non-adjacent Recall@50 | 0.01760262355279904 | [0.006772575798867828, 0.031266686947700684] | 20 |
| one_hop → pure_coupling_salton | Recall@20 | -0.0013742195289398655 | [-0.018784195407559018, 0.016535411403832457] | 20 |
| one_hop → pure_coupling_salton | Recall@50 | 0.002067512737656777 | [-0.021709756769267768, 0.026983365945836363] | 20 |
| one_hop → pure_coupling_salton | nDCG@20 | 0.002492896747891512 | [-0.044863571742335476, 0.05221742911221939] | 20 |
| one_hop → raw_coupling | Non-adjacent Recall@20 | 0.0033460838158337093 | [-0.00012389985473810136, 0.007742730230552413] | 20 |
| one_hop → raw_coupling | Non-adjacent Recall@50 | 0.01350995132222135 | [0.0052865535068234455, 0.023402167392395857] | 20 |
| one_hop → raw_coupling | Recall@20 | -0.00937090561270348 | [-0.02926144584039321, 0.01277805008904284] | 20 |
| one_hop → raw_coupling | Recall@50 | -0.0014335177329401557 | [-0.026422959414833656, 0.025015909586526552] | 20 |
| one_hop → raw_coupling | nDCG@20 | -0.01948395828661724 | [-0.06623004612306226, 0.02830928729769806] | 20 |
| ours_salton → pure_coupling_salton | Non-adjacent Recall@20 | -0.00013221360895779508 | [-0.003058139534883721, 0.0026614987080103357] | 20 |
| ours_salton → pure_coupling_salton | Non-adjacent Recall@50 | 0.0011945031712473576 | [0.0, 0.0034672304439746313] | 20 |
| ours_salton → pure_coupling_salton | Recall@20 | -0.003493048795794627 | [-0.007402040807578519, -0.0006076727840687227] | 20 |
| ours_salton → pure_coupling_salton | Recall@50 | -0.010694384569504453 | [-0.018330274396292378, -0.004859567158383197] | 20 |
| ours_salton → pure_coupling_salton | nDCG@20 | -0.020079748850968544 | [-0.03615149474993772, -0.006412543277010248] | 20 |
| ours_salton → raw_coupling | Non-adjacent Recall@20 | -0.0024180325025784264 | [-0.00753182611637204, 0.003316163221823599] | 20 |
| ours_salton → raw_coupling | Non-adjacent Recall@50 | -0.0028981690593303327 | [-0.008767602767602767, 0.002607121945960672] | 20 |
| ours_salton → raw_coupling | Recall@20 | -0.011489734879558244 | [-0.022955363273262842, -0.0007313734639384669] | 20 |
| ours_salton → raw_coupling | Recall@50 | -0.014195415040101387 | [-0.023711164733919446, -0.005257515640810839] | 20 |
| ours_salton → raw_coupling | nDCG@20 | -0.042056603885477294 | [-0.08130592111025542, -0.006398745025482173] | 20 |
| pure_coupling_salton → raw_coupling | Non-adjacent Recall@20 | -0.0022858188936206313 | [-0.006555446649786272, 0.001469477213113349] | 20 |
| pure_coupling_salton → raw_coupling | Non-adjacent Recall@50 | -0.00409267223057769 | [-0.010277964333190146, 0.001551843228862498] | 20 |
| pure_coupling_salton → raw_coupling | Recall@20 | -0.007996686083763615 | [-0.01756950758512006, 0.0012465120152697232] | 20 |
| pure_coupling_salton → raw_coupling | Recall@50 | -0.003501030470596933 | [-0.014132525696251255, 0.008243216147414047] | 20 |
| pure_coupling_salton → raw_coupling | nDCG@20 | -0.02197685503450875 | [-0.053583274623429204, 0.00803700440672725] | 20 |
| cross_cluster_anchors → flat_top3_seeds | Non-adjacent Recall@20 | -0.0034965663999943506 | [-0.007699849893506994, 0.00023884820454371877] | 20 |
| cross_cluster_anchors → flat_top3_seeds | Non-adjacent Recall@50 | -0.0024086959145391365 | [-0.01414755406945474, 0.008886114786986003] | 20 |
| cross_cluster_anchors → flat_top3_seeds | Recall@20 | 0.006827203262582281 | [-0.004229393508414889, 0.020920302550277492] | 20 |
| cross_cluster_anchors → flat_top3_seeds | Recall@50 | 0.013623724713220944 | [-0.01420543814371904, 0.038939388837428646] | 20 |
| cross_cluster_anchors → flat_top3_seeds | nDCG@20 | 0.01121263242509932 | [-0.053871921080531335, 0.07669442866899598] | 20 |
