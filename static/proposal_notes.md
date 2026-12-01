1. I think using mean filtering as your baseline is uninteresting because you pretty much know it's going to be the worst before you even start. But I guess you have two other classical methods in there as well so I won't object. At least you'll be able to see how much better the other methods are compared to just using uniform averaging, which does have value.

    My intention was to measure what result the bare minimum method gets us. I felt that without this minimum baseline, we wouldn’t know how much better other classical methods are.

2. I'm not entirely sure your description of purpose of the "validation set" is correct. The validation set when training a deep model is typically used as a test of whether the model is overfitting. If your intended use of your "validation set" is something else, you may have to have a fourth set. Could you please clarify the purpose of your "validation set"? I don't know why you'd need a validation set for the purpose of optimizing hyperparameters.

    I want to use the validation set for both purposes: selecting the hyperparameters and preventing overfitting during training. I will select the hyperparameter values with the lowest validation loss for the final evaluation. To prevent overfitting on training data, I stop when validation loss stops falling. The test set remains unseen until the final evaluation.
    Classical methods will also be tuned on this set.

3. Please clarify what "statistical test(s)" you're going to be using, why they are the right tests for your data, and what data populations you'll be comparing.

    The simplest way to compare algorithms is to take their average performance (PSNR/SSIM) on the images in the test set, and pick the one with the highest metric score. This is good enough when there is a large difference between two algorithms: e.g. mean PSNR of 28 vs mean PSNR of 35. The latter score is obviously better. However, some algorithms in my project may get very similar scores: e.g. DnCNN with PSNR of 35 and BM3D with PSNR of 35.3. This small difference is not enough to select the better method. So, I will be comparing performance of methods on each image, e.g. PSNR of DnCNN and PSNR of BM3D. For example, given 150 test images, my data population for this statistical test will be 150 PSNR values for DnCNN compared against 150 PSNR values for BM3d. This is a pairwise comparison on the test set drawn from the dataset. Wilcoxon signed rank test works for this case: the data is paired (same image for both methods) and their distribution is not necessarily normal. This test determines the difference between methods is due to chance (p<0.05). If p>0.05, the difference could be due to chance, and we cannot determine which method is truly better. The statistical test does not replace the mean PSNR/SSIM.

4. For trial 3, how do you define "complexity"? This is very ambiguous. There are many different kinds of complexity: time complexity, space complexity, or maybe you mean complexity in the sense of "sophistication"? Please clarify.

    I used the specific terminology for the wrong purpose here. My intention was to measure number of tunable parameters and hyperparameters (how ‘complex’ a model is). I also want to include runtime (average denoising time per image) and memory usage to get a better view of performance-complexity tradeoff. Since DnCNN is the only method here with learnable parameters, I will not directly compare its parameter count against other methods. In this trial, I will test the methods on the test set.

5. I don't think some of the things you call trials are actually trials. Trial #4 for example sounds like it is analysis of the data you produced from the earlier trials rather than a new trial that produces new raw data.

    I agree, trial 4 is an analysis. I will remove it from the list of trials and instead call it an analysis.
    Trial 3 will produce new data: runtime and memory usage. So I will keep it in the list of trials. The comparison of these measurements will happen in the analysis section.

6. Project scope and feasibility looks good. No concerns.

