using OpenCvSharp;
using Sylpf.Vision;

namespace Sylpf.Effects;

public static class ImageEffects
{
    public static string AdjustBrightnessAndContrast(
        string inputPath,
        string outputPath,
        double contrast = 1.0,
        int brightness = 0)
    {
        if (!double.IsFinite(contrast) || contrast is < 0.0 or > 3.0)
        {
            throw new ArgumentOutOfRangeException(
                nameof(contrast),
                "O contraste deve estar entre 0 e 3.");
        }
        if (brightness is < -100 or > 100)
        {
            throw new ArgumentOutOfRangeException(
                nameof(brightness),
                "O brilho deve estar entre -100 e 100.");
        }

        using var source = ImageProcessor.LoadImage(inputPath);
        using var adjusted = new Mat();
        source.ConvertTo(adjusted, MatType.CV_8U, contrast, brightness);
        return ImageProcessor.SaveImage(adjusted, outputPath);
    }

    public static string Blur(
        string inputPath,
        string outputPath,
        int kernelSize = 9)
    {
        if (kernelSize is < 3 or > 101 || kernelSize % 2 == 0)
        {
            throw new ArgumentOutOfRangeException(
                nameof(kernelSize),
                "O tamanho do desfoque deve ser ímpar e estar entre 3 e 101.");
        }

        using var source = ImageProcessor.LoadImage(inputPath);
        using var blurred = new Mat();
        Cv2.GaussianBlur(
            source,
            blurred,
            new Size(kernelSize, kernelSize),
            0);
        return ImageProcessor.SaveImage(blurred, outputPath);
    }
}
