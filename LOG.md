day 1

[ Prompt: 124.4 t/s  - prefill, how fast the model read your input 
All your tokens are fed into the model at once, which is a set of layers. each token becomes a vector. All tokens are passed through the model and then on the last token they produce the first token output. 


| Generation: 47.4 t/s ] - decode, how fast they wrote the reply. Output comes out one at a time, and the weights need to be reread every single time a new token is generated, so this is limited by memory bandwidth (since you need to move the weights from memory each time, which takes much longer than doing math)

t/s - tokens per second 

day 2

Ran "hi!" 2 tokens -> ttft around 38 ms
Ran  long prompt 2515 tokens  -> ttft around 4434 ms 

so noticed that ttft seems to grow much bigger as you introduce a longer prompt. Bc in prefill every single token is multiplied by all the weights, ttft scales because at a longer prompt you're still computing all the weights multiplied by each token. but the cost per token (prefill time / num of tokens) goes down because loading the weights is a fixed cost that's spread out across the larger prompts more thinly. 
Decode slowed 22.0 → 24.5 ms/token with the long prompt, because each step also reads a bigger KV cache.


Transformers deep learning video: 

it seems like the role of the transformers is just essentially, by starting out with a set of tokens in their embeddings form, being able to make each embedding context dependent and by the end use that to predict the most likely token that comes next. This is done through attention blocks where this meaning amongst each other token is transfered, with a feed forward layer (each token processed alone w/ no communication with others). Ultimately, only the last token is used to predict the next. that vector is multiplied with an unembedding token to get you the logits, score for every word in the dict. running softmax on the logits yields you a probability distribution, and here temperature is what determines how dominating the highest weighted logit is.

Attention deep learning video: 

In a single head of attention: the mechanism works where the query vectors essentially maps out some form of semantic question for each token (ie for nouns are there any adjectives around me?). The key vectors are essentially then the "answers" to this semantic relationship mapping out what's related to what, with some insurance that future tokens don't influence the mapping for the current token (given that we're predicting next tokens for all tokens simultaneously during training). This is calculated where you dot the query and key and you get one score per token pair, mask it by setting future tokens to -inf and then you softmax it. 
The value vector then is what's multiplied to the softmaxed scores, summed, and then actually added to each embedding to update them (where the value matrix is the product of 2 smaller dimension matrices), to recognize what should be actually added to the embeddings to encode the relationship. 
In multi headed attention, you're essentially simultaneously running multiple of these query key value sets, to encode different semantic meaning. The changes produce a set of update candidates for each individual embedding, that are summed then added to the original embedding.


Max decode speed estimation: 
My chip apple M1 - > 68 GB / s , 8 cores so 2.6 TFLOPS 
Model: Qwen2.5-1.5B-Instruct 28 layers, dmodel 1536, dhead 128

28 x 1536^2 x 2 x 2 x 6 flops -> flops for the whole model (1 token to fully pass thru)

28 x 1536^2 x 2 x 2 x 6 flops / 2.6 Tflops = 0.00061 s/t  

so then 1639 t/s

stored bytes: 2 x 2 x 28 x 2 x 128 bytes 

2 x 2 x 28 x 2 x 128 bytes (for kv cache)

Memory needed for weights: 
~1.5B params × 2 bytes (assumed 2 bytes per parameter) ≈ 3.1 GB → 3.1 GB ÷ 68 GB/s ≈ 0.045 s per token 

1/0.045 = 22.2 tokens per sec 

But we were actually running 4 bit quantization, each token around 1 byte

So file is roughly 1gb not 3.1 

So 68GB/s / 1GB = 64-68 t/s roguhly

So our predicted speed is 64-68 t/s, bottlenecked by our memory bandwidth. Efficiency w/ actual measured 47.4 is like 70% of our theoretical max.


load.py: 

[{'TTFT': 19.966760873794556, 'total_time': 35.65026879310608, 'tokens_per_sec': 22.44395844418027, 'id': 0}, {'TTFT': 29.65904688835144, 'total_time': 41.21977710723877, 'tokens_per_sec': 32.869896001826554, 'id': 1}, {'TTFT': 0.29215002059936523, 'total_time': 9.5191330909729, 'tokens_per_sec': 23.84311300043317, 'id': 2}, {'TTFT': 0.29038524627685547, 'total_time': 19.878010034561157, 'tokens_per_sec': 23.58632069960469, 'id': 3}, {'TTFT': 9.557397842407227, 'total_time': 29.59886884689331, 'tokens_per_sec': 23.25178625339879, 'id': 4}, {'TTFT': 0.28399229049682617, 'total_time': 18.208405256271362, 'tokens_per_sec': 23.59909921779252, 'id': 5}, {'TTFT': 0.28178906440734863, 'total_time': 14.886137008666992, 'tokens_per_sec': 23.623101922575394, 'id': 6}, {'TTFT': 18.24955701828003, 'total_time': 35.920361042022705, 'tokens_per_sec': 22.579617739175845, 'id': 7}, {'TTFT': 14.932984828948975, 'total_time': 33.414095878601074, 'tokens_per_sec': 23.266999416038605, 'id': 8}]

llama-index runs 4 slots at a time, the rest were queued -> whihc is why their ttft for the ones queued after hits right when the first 4 finish. 
When you batch, it also trades individual request processing speed for total throughput. Although they decode slower (23 t/s vs typical 45t/s for the computer), in parallel they get up to 4x 23 t/s 


Anyscale paper: 

1. Throughput vs concurrency (1 → 64): Probably will remain linear up to around the period it becomes compute bound (based on num of concurrent requests when compute outweighs loading the weights), then flattens (bc throughput is alr outputting at maximum)
2. TTFT: I don't think there's a cliff if vLLM doesn't have a set number of slots? Depends what the max batch size is? 
3. At 4 users, probably less of a drop, but as it pushes to 64 concurrent users there will be more of a drop since inference starts to be compute bound by the gpu 
4. What limits it is probably running out of kv cache memory

The TTFT cliff: with llama.cpp, TTFT exploded at 8 because there were only 4 slots. Will vLLM have a cliff, and if so, at what concurrency? What would cause it?
Per-user decode speed: alone vs at 64 concurrent users, how much slower does each user get? More or less of a drop than llama.cpp’s 45 → 23?
What eventually limits it: when it stops scaling, is it KV cache memory, compute, or something else?

Sunday: 

1. remained linear throughout a higher concurrency, flattened in between 64 - 128
2. doesn't seem like there was a cliff, all held consisstently under 0.9s compared to llama cpp's 14s . new requests joined the running batch  
3. seems to be a jump at around concurrency 64 in total time, but if ttft is small, then its decode taking up the most time. Hitting compute bound 
4. the data points to vllm being compute bound

PagedAttention paper: 

Fragmentation limits batch size because when you're allocating a fixed amount of memory for the KV cache statically for different prompts/model responses, you lose a lot of memory due to the dynamic nature of the requests/responses vs allocating contiguous memory blocks at once to account for the max output length. For example, you lose on internal fragmentation when you over provision for output sequences and the output is actually shorter than you envisioned. You lose on external fragmentation in the gaps between these different sized allocation blocks. And slots you reserve for certain requests sit empty most of the time reserved for future tokens. Less usable memory means fewer kv caches fit at once, so you can only run the gpu with in small batches at once and decode stays memory bound. 

Prediction 

Hypothesis: 

Max seq lens: 1 vs default: 

Throughput: Probably looks similar to what we got last week, where if you're just running 1 req w/ no batching throughput remains consistent and 64 reqs wait behind each other, one at a time. So consistent throughput prolly 51 t/s at every concurrency lvl 
p99: Most of the time spent in concurrency 64 is probably being in queue? Since with max seq lens 1 you're not batching so you're waiting on one at a time. At concurrency 64, last request waits behind 63 others each taking around 4 secs, ttft prolly 63 x 4 
Cost per token at 64: ou already have the real figure: 2,752 vs 51 t/s ≈ 54× cheaper, not 64×. The gap is because batching isn’t perfectly free.


Short in / long out vs long in /short out workloads: 

Which one batches better, and why? probably short in/ long out? Since decode is memory bound, batching short requests is nearly free. 

How does TTFT behave for each as concurrency rises?
TTFT faster for the short in / long out, since prefill would take a longer time. As concurrency rises big prefills compete in long in / short out. 

Does the throughput knee move earlier or later than in your current sweep?
Earlier for long in / short out, since large requests need more compute initially 

Long prompts fill KV memory fast. Does your prediction #4 (KV memory as the wall) finally come true here?
Long in short out might hit it, since you're storing the whole kv for the long input plus subsequent growing kv 


9/11/26 run

7B instruct 

GPU KV cache size: 527,904 tokens, Maximum concurrency for 32,768 tokens per request: 16.11x

Control run: 

CONCURRENCY:  1
TTFT p50 0.033034030988346785 p95 0.0398436757735908 p99 0.04788171457941645
end to end p50 4.536798927932978 p95 4.546194120828295 p99 4.54874776422279
aggregate output throughput 44.09859578382226
total throughput 49.16993429896182
CONCURRENCY:  2
TTFT p50 0.04988991597201675 p95 0.058491370861884204 p99 0.06038514813408256
end to end p50 4.591034258482978 p95 4.605152662750333 p99 4.6052453003195115
aggregate output throughput 87.08471540030341
total throughput 97.0994576713383
CONCURRENCY:  4
TTFT p50 0.0566631339606829 p95 0.06766894654138014 p99 0.06804113928112202
end to end p50 4.6230000234209 p95 4.641368204413448 p99 4.6428986937890295
aggregate output throughput 172.84543367216003
total throughput 192.72265854445843
CONCURRENCY:  8
TTFT p50 0.06760265649063513 p95 0.08704555500880815 p99 0.08785543339094147
end to end p50 4.6791327794780955 p95 4.692833680601325 p99 4.6933298788813405
aggregate output throughput 341.291862095363
total throughput 380.5404262363298
CONCURRENCY:  16
TTFT p50 0.09489824355114251 p95 0.11409377377713098 p99 0.11597313943784683
end to end p50 4.822779620997608 p95 4.846940081566572 p99 4.84908580145333
aggregate output throughput 661.9006254269005
total throughput 738.0191973509941
CONCURRENCY:  32
TTFT p50 0.11840715102152899 p95 0.18476738206809387 p99 0.18714394817710855
end to end p50 4.7827478320105 p95 4.839274415100226 p99 4.840971300733509
aggregate output throughput 1330.9558792190535
total throughput 1484.0158053292446
CONCURRENCY:  64
TTFT p50 0.17162694747094065 p95 0.3351973159296904 p99 0.4174366246210411
end to end p50 5.22504177497467 p95 5.3961257570190355 p99 5.411255942028947
aggregate output throughput 2415.4823717175823
total throughput 2693.262844465104
CONCURRENCY:  128
TTFT p50 0.2841250995406881 p95 0.5826460503565608 p99 0.6201119298685808
end to end p50 6.3329307495150715 p95 6.490150980808539 p99 6.5727112326317005
aggregate output throughput 3991.099

long in run: 
CONCURRENCY:  1
TTFT p50 0.3454133699997328 p95 0.3489750105072744 p99 0.3515870680613443
end to end p50 1.461031955492217 p95 1.4659166795143392 p99 1.4666611556324642
aggregate output throughput 34.21173088131044
total throughput 1689.0973006056986
CONCURRENCY:  2
TTFT p50 0.6257487919647247 p95 0.6740871689515189 p99 0.6741806828486733
end to end p50 1.8007293114205822 p95 1.8061061323503964 p99 1.8076877898874226
aggregate output throughput 55.49169771746832
total throughput 2739.7291632446313
CONCURRENCY:  4
TTFT p50 0.9660183945088647 p95 1.2276749299140646 p99 1.3393997463036795
end to end p50 2.4698034190223552 p95 2.6034347660664934 p99 2.7535059780254962
aggregate output throughput 80.76746627178333
total throughput 3987.641248837203
CONCURRENCY:  8
TTFT p50 1.1260003704810515 p95 2.4031041119480503 p99 2.663122037331341
end to end p50 3.773828757519368 p95 5.030714232486207 p99 5.37386743765208
aggregate output throughput 104.97883120530251
total throughput 5183.001731914295
CONCURRENCY:  16
TTFT p50 1.175318761554081 p95 4.548930996644775 p99 5.290490653506712
end to end p50 6.535844902507961 p95 9.83604008387192 p99 10.565483391430462
aggregate output throughput 121.28828203444377
total throughput 5988.381509921846
CONCURRENCY:  32
TTFT p50 1.26384844846325 p95 9.040149765112435 p99 10.928781633093022
end to end p50 12.483502608491108 p95 20.157487933436638 p99 22.05585578006576
aggregate output throughput 127.4491085869125
total throughput 6293.436982021739
CONCURRENCY:  64
TTFT p50 9.249387918505818 p95 19.042343678796897 p99 23.108470517193194
end to end p50 25.386171829944942 p95 35.149949266779004 p99 39.21752823921851
aggregate output throughput 125.73431485943026
total throughput 6210.361615674454
CONCURRENCY:  128
TTFT p50 34.78272661805386 p95 39.641218173695954 p99 47.70725425900542
end to end p50 50.985957142023835 p95 55.844784503686235 p99 63.90159670697641
aggregate output throughput 125.18765511157318
total throughput 6184.054996229492

short in run: 

CONCURRENCY:  1
TTFT p50 0.03532416059169918 p95 0.03950417638407089 p99 0.04114495255053044
end to end p50 11.420695167966187 p95 11.45172904735664 p99 11.45952693823725
aggregate output throughput 43.79666460818317
total throughput 47.16900778301328
CONCURRENCY:  2
TTFT p50 0.06751739047467709 p95 0.06906624742550775 p99 0.06948391216574237
end to end p50 11.51609243749408 p95 11.546422131056897 p99 11.553888858137652
aggregate output throughput 86.81706818646919
total throughput 93.5019824368273
CONCURRENCY:  4
TTFT p50 0.06819087301846594 p95 0.07188647831208073 p99 0.07372421445907094
end to end p50 11.581081454467494 p95 11.61324699940742 p99 11.614418483399787
aggregate output throughput 172.6396227185304
total throughput 185.93287366785725
CONCURRENCY:  8
TTFT p50 0.07812738453503698 p95 0.10075859348289669 p99 0.10208824364701286
end to end p50 11.732185855973512 p95 11.763829488359624 p99 11.765679554068484
aggregate output throughput 340.50492546358595
total throughput 366.72380472428205
CONCURRENCY:  16
TTFT p50 0.1191145510529168 p95 0.16342171667492947 p99 0.17108218261040747
end to end p50 12.173492442991119 p95 12.21930853765807 p99 12.222125461358809
aggregate output throughput 656.1576371597411
total throughput 707.0303589657822
CONCURRENCY:  32
TTFT p50 0.17095088446512818 p95 0.2613946661062073 p99 0.26441600743564775
end to end p50 12.112549945479259 p95 12.197978778765536 p99 12.199694994891761
aggregate output throughput 1317.9499915706845
total throughput 1420.9354276307624
CONCURRENCY:  64
TTFT p50 0.24838229652959853 p95 0.48122940128087066 p99 0.4841341958963312
end to end p50 13.314275557000656 p95 13.440070147044025 p99 13.44214564903523
aggregate output throughput 2394.4439574738108
total throughput 2583.848215828673
CONCURRENCY:  128
TTFT p50 0.4525609054835513 p95 0.772425243962789 p99 0.8779608309897594
end to end p50 16.203062101034448 p95 16.33737631503027 p99 16.42539487699629
aggregate output throughput 3936.4672719922473
total throughput 4249.554811543162

Quality check:
questions correct: 21
number of errors: 0
accuracy percentage: 0.42


Qwen 7B instruct AWQ

GPU KV cache size: 685,584 tokens, Maximum concurrency for 32,768 tokens per request: 20.92x

questions correct: 16
number of errors: 0
accuracy percentage: 0.32

control:

CONCURRENCY:  1
TTFT p50 0.02062859747093171 p95 0.03559333520825021 p99 0.035935508325928824
end to end p50 1.6117805404937826 p95 1.6272062963689677 p99 1.6339861900045072
aggregate output throughput 123.98041952637672
total throughput 138.23816777191004
CONCURRENCY:  2
TTFT p50 0.02847712842049077 p95 0.03742193420184776 p99 0.04604075465817005
end to end p50 1.6374346250086091 p95 1.653468010254437 p99 1.6640159930929075
aggregate output throughput 244.01128748420356
total throughput 272.072585544887
CONCURRENCY:  4
TTFT p50 0.03442452952731401 p95 0.056138371484121305 p99 0.05718351366696879
end to end p50 1.6568933094968088 p95 1.6775951983581763 p99 1.67850620672456
aggregate output throughput 481.9835311072021
total throughput 537.4116371845304
CONCURRENCY:  8
TTFT p50 0.04437280894489959 p95 0.07265925960964523 p99 0.07432633458869532
end to end p50 1.6990763730136678 p95 1.724416275182739 p99 1.7255061155266593
aggregate output throughput 935.9356896105229
total throughput 1043.568293915733
CONCURRENCY:  16
TTFT p50 0.060344965022522956 p95 0.09983366061351262 p99 0.10232431640150025
end to end p50 1.8572077485150658 p95 1.8857997284387238 p99 1.887174435162451
aggregate output throughput 1716.0535116152305
total throughput 1913.399665450982
CONCURRENCY:  32
TTFT p50 0.11244240042287856 p95 0.17414651504950598 p99 0.177206885520136
end to end p50 2.185460354492534 p95 2.2234514178475364 p99 2.2261025643686296
aggregate output throughput 2906.505849925234
total throughput 3240.754022666636
CONCURRENCY:  64
TTFT p50 0.17090806597843766 p95 0.3336007117468398 p99 0.33883383198990485
end to end p50 3.2792241874267347 p95 3.383489929517964 p99 3.3861153225123415
aggregate output throughput 3840.6368777443477
total throughput 4282.310118684947
CONCURRENCY:  128
TTFT p50 0.31759277946548536 p95 0.5767441552481611 p99 0.6044158976199105
end to end p50 5.715385435032658 p95 5.897524111380335 p99 5.946052928415593
aggregate output throughput 4403.49970310724
total throughput 4909.902168964572

long in: 

CONCURRENCY:  1
TTFT p50 0.355637586559169 p95 0.35998048639739866 p99 0.36511243173852564
end to end p50 0.7532481515081599 p95 0.7591995615395717 p99 0.7598285001830664
aggregate output throughput 66.39010024766132
total throughput 3277.803730665004
CONCURRENCY:  2
TTFT p50 0.6521881239605136 p95 0.7106957061856519 p99 0.711455335469218
end to end p50 1.1202875610324554 p95 1.125186509534251 p99 1.1252289541810752
aggregate output throughput 89.17107575171485
total throughput 4402.543205629197
CONCURRENCY:  4
TTFT p50 1.048979622486513 p95 1.3969342320750002 p99 1.409032941230107
end to end p50 1.8479370724526234 p95 1.852993894572137 p99 1.8651486066891811
aggregate output throughput 108.1534056123127
total throughput 5339.7364227154
CONCURRENCY:  8
TTFT p50 1.4899859824799933 p95 2.556895314675057 p99 2.8294002007157544
end to end p50 3.308575000439305 p95 4.349361185199814 p99 4.718656607327285
aggregate output throughput 120.32043309114707
total throughput 5940.445382521977
CONCURRENCY:  16
TTFT p50 1.561511687526945 p95 4.872622383991255 p99 5.656559198357862
end to end p50 6.381390576949343 p95 9.661346855416193 p99 10.44862243203097
aggregate output throughput 125.02323165547806
total throughput 6172.7876444298745
CONCURRENCY:  32
TTFT p50 1.3597396190161817 p95 9.677636899414935 p99 11.70105087420787
end to end p50 13.196112301491667 p95 21.358866821700936 p99 23.39594208534574
aggregate output throughput 122.00822791267036
total throughput 6024.766294327663
CONCURRENCY:  64
TTFT p50 9.980279690003954 p95 20.560198725317605 p99 24.938901867339148
end to end p50 27.390881880477536 p95 37.92063336307183 p99 42.30769115205038
aggregate output throughput 117.3972559497709
total throughput 5798.571479480922
CONCURRENCY:  128
TTFT p50 37.579668042075355 p95 42.89211195959942 p99 51.603904952134464
end to end p50 55.09202002850361 p95 60.3970321380475 p99 69.10676047358662
aggregate output throughput 116.24497855935908
total throughput 5742.30214477544

short in:

CONCURRENCY:  1
TTFT p50 0.021401403995696455 p95 0.030013439751928668 p99 0.03496779305045493
end to end p50 4.067543387005571 p95 4.102649111259962 p99 4.11822994852555
aggregate output throughput 123.09361820475488
total throughput 132.57182680652102
CONCURRENCY:  2
TTFT p50 0.031530679494608194 p95 0.04698666294571012 p99 0.05189609006396496
end to end p50 4.124353220453486 p95 4.157852896308759 p99 4.167364943237044
aggregate output throughput 242.28859251204582
total throughput 260.94481413547334
CONCURRENCY:  4
TTFT p50 0.03913420101162046 p95 0.057393091137055305 p99 0.05844269789406099
end to end p50 4.160879778501112 p95 4.1825559683376925 p99 4.184428027207032
aggregate output throughput 480.1717640359201
total throughput 517.1449898666859
CONCURRENCY:  8
TTFT p50 0.059385977452620864 p95 0.07964403564692475 p99 0.0820124997838866
end to end p50 4.308890732994769 p95 4.319554118812084 p99 4.320630618236027
aggregate output throughput 927.4986321104818
total throughput 998.9160267829889
CONCURRENCY:  16
TTFT p50 0.10116696747718379 p95 0.1319150125142187 p99 0.13483066815300845
end to end p50 4.700980122492183 p95 4.733878256409662 p99 4.737283252254128
aggregate output throughput 1698.1910194709913
total throughput 1829.8538919493517
CONCURRENCY:  32
TTFT p50 0.15694932552287355 p95 0.24754620515741407 p99 0.2499118597456254
end to end p50 5.564156170992646 p95 5.584652497584466 p99 5.589995366240618
aggregate output throughput 2875.054343929988
total throughput 3099.7128872736425
CONCURRENCY:  64
TTFT p50 0.2624681270099245 p95 0.4618031314748805 p99 0.5404701626044698
end to end p50 8.586503822996747 p95 8.642615029995795 p99 8.663293276471085
aggregate output throughput 3721.5662105779998
total throughput 4015.9479127819236
CONCURRENCY:  128
TTFT p50 0.5603914060629904 p95 0.8407094960042741 p99 0.8800708934327122
end to end p50 14.595766428974457 p95 14.791256204119417 p99 14.794942285602447
aggregate output throughput 4356.743072960955
total throughput 4703.257314010009


11/11/26: 

res quality check:
                          model  correct  no_response  truncated
0      Qwen/Qwen2.5-7B-Instruct     0.42           18          0
1  Qwen/Qwen2.5-7B-Instruct-AWQ     0.32           13          0


Concurrency vs throughput: 

We can see that in both total and output throughput, control and short in thoroughput increase linearly w/ increased concurrency. In the total case though, long in prompts seem to flatten asymptotically in throughput, and in the case of output throughput it also climbs (though its less visible bc only 50 output tokens per req) and then flattens around the same time. We see the convergence in total throughput because I'm assuming you just hit the compute capacity of the gpu in prefill and then it maintains that throughput even if you increase concurrency. Then bc requests per second is limited by prefill decode is limited as well. 


TTFT vs concurrency

From the graph, you can see how p99 ttft increases linearly for long_in prompts vs p50. There is also an elbow around 32 for long in p50. 99th percentile ttft probably scales linearly the whole time because even below 32, prefills are heavy enough that you still have to wait in queue and this scales as concurrency increases. For p50, we hit an elbow around 32 because that's when compute hits its limit. and we previously showed that at max compute our gpu processes around 6200 tokens, which divided by around 2050 total tokens per request is around 3 requests processed per sec. This only means more time in the system for requests - when concurrency increases, then total time in system = concurrency / 3 would also scale linearly for the p50 case after then, and they start to converge as you keep increasing concurrency. 


Concurrency vs per user decode: 

As concurrency increases, we can see that eventually control and short in per user decode remains mostly flat at around 43 t/s until around concurrency 32 then starts dropping gradually to around 33 t/s at 128. Since decode is memory bound, extra users ride along the shared weight load for free, up until around 32 before requests start being compute bound. Prefill work is light in these situations w/ the prompts so nothing competes for compute. Meanwhile, vs the long in situation, decode work is usually shared w/ large prefill work, which quickly saturates gpu computation.Hence from around 4 to 32, we see decode dropping rapidly, around half every time concurrency doubles. By 64 and beyond, gpus are operating at max capacity, and also instead of admitting new requests to the batch, vllm adds them to the queue. Median decode (1 token per pass / time per pass) settles at around 3 t/s. 

Concurrency vs speedup ratio: 

We can see that as concurrency increases, the speedup ratio decreases in a similar pattern between control and short in prompts (slight -> rapid), whereas in long in the decrease is more rapid at the start and flattens. 
In the cases of short in and control (which are relatively more decode heavy), awq is around 2.8x faster at low concurrency (matching how much smaller the weights are, 15 gb vs 5.5gb), showing how decode is directly a result of moving fewer bytes into memory. As concurrency rises though the gpu becomes compute bound and the advantage shrinks. 
In the long in case, prefill is heavy and compute bound vs a lighter decode, so quantization doesn't help as much and hence the initial speedup ratio is lower at around 1.9x. Once past around concurrency 32, quantization actually slows down processing compared to fp16, because even though weights are stored at 4-bit, the math is still processed at 16 bits so you have to expand 4 bit weights back to 16 bit on the fly at every pass. Hence quantization can speed up memory bound work but slow down compute bound work. 