import Foundation
import ImageIO
import Vision

// macOS Vision OCR helper: reads an image path, prints recognized lines as JSON.
// Usage: vision_ocr <image.png>

guard CommandLine.arguments.count >= 2 else {
    fputs("usage: vision_ocr <image>\n", stderr)
    exit(2)
}

let path = CommandLine.arguments[1]
let url = URL(fileURLWithPath: path) as CFURL
guard let source = CGImageSourceCreateWithURL(url, nil),
      let cgImage = CGImageSourceCreateImageAtIndex(source, 0, nil) else {
    fputs("failed to load image: \(path)\n", stderr)
    exit(1)
}

let request = VNRecognizeTextRequest()
request.recognitionLevel = .accurate
request.usesLanguageCorrection = true
request.recognitionLanguages = ["zh-Hans", "en-US"]
request.minimumTextHeight = 0.0

let handler = VNImageRequestHandler(cgImage: cgImage, options: [:])
do {
    try handler.perform([request])
    let observations = request.results ?? []
    var items: [[String: Any]] = []
    for observation in observations {
        guard let candidate = observation.topCandidates(1).first else { continue }
        let box = observation.boundingBox
        items.append([
            "text": candidate.string,
            "confidence": Double(candidate.confidence),
            "bbox": [Double(box.origin.x), Double(box.origin.y),
                     Double(box.size.width), Double(box.size.height)]
        ])
    }
    items.sort { a, b in
        let boxA = a["bbox"] as! [Double]
        let boxB = b["bbox"] as! [Double]
        if abs(boxA[1] - boxB[1]) > 0.01 {
            return boxA[1] > boxB[1]
        }
        return boxA[0] < boxB[0]
    }
    let data = try JSONSerialization.data(
        withJSONObject: items, options: [.prettyPrinted, .sortedKeys]
    )
    print(String(data: data, encoding: .utf8)!)
} catch {
    fputs("OCR error: \(error)\n", stderr)
    exit(1)
}
