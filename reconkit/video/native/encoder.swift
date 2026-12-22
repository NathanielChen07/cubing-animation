// Reads raw BGRA frames from stdin and writes an H.264 MP4 using AVFoundation.
// usage: encoder <width> <height> <fps> <out.mp4>
import AVFoundation
import Foundation

let args = CommandLine.arguments
guard args.count == 5, let W = Int(args[1]), let H = Int(args[2]), let FPS = Int32(args[3]) else {
    fputs("usage: encoder W H FPS out.mp4\n", stderr); exit(1)
}
let url = URL(fileURLWithPath: args[4])
try? FileManager.default.removeItem(at: url)
let writer = try! AVAssetWriter(outputURL: url, fileType: .mp4)
let settings: [String: Any] = [
    AVVideoCodecKey: AVVideoCodecType.h264,
    AVVideoWidthKey: W,
    AVVideoHeightKey: H,
    AVVideoCompressionPropertiesKey: [
        AVVideoAverageBitRateKey: 16_000_000,
        AVVideoProfileLevelKey: AVVideoProfileLevelH264HighAutoLevel,
        AVVideoMaxKeyFrameIntervalKey: 60,
    ],
]
let input = AVAssetWriterInput(mediaType: .video, outputSettings: settings)
input.expectsMediaDataInRealTime = false
let adaptor = AVAssetWriterInputPixelBufferAdaptor(
    assetWriterInput: input,
    sourcePixelBufferAttributes: [
        kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA,
        kCVPixelBufferWidthKey as String: W,
        kCVPixelBufferHeightKey as String: H,
    ])
writer.add(input)
writer.startWriting()
writer.startSession(atSourceTime: .zero)

let frameBytes = W * H * 4
var buf = [UInt8](repeating: 0, count: frameBytes)
var frame: Int64 = 0
let stdin = FileHandle.standardInput
while true {
    var got = 0
    while got < frameBytes {
        let d = stdin.readData(ofLength: frameBytes - got)
        if d.isEmpty { break }
        d.copyBytes(to: &buf[got], count: d.count)
        got += d.count
    }
    if got < frameBytes { break }
    while !input.isReadyForMoreMediaData { usleep(1000) }
    var pb: CVPixelBuffer?
    CVPixelBufferPoolCreatePixelBuffer(nil, adaptor.pixelBufferPool!, &pb)
    guard let px = pb else { fputs("no pixel buffer\n", stderr); exit(2) }
    CVPixelBufferLockBaseAddress(px, [])
    let base = CVPixelBufferGetBaseAddress(px)!.assumingMemoryBound(to: UInt8.self)
    let bpr = CVPixelBufferGetBytesPerRow(px)
    buf.withUnsafeBufferPointer { src in
        for y in 0..<H {
            memcpy(base + y * bpr, src.baseAddress! + y * W * 4, W * 4)
        }
    }
    CVPixelBufferUnlockBaseAddress(px, [])
    adaptor.append(px, withPresentationTime: CMTime(value: frame, timescale: FPS))
    frame += 1
}
input.markAsFinished()
let sem = DispatchSemaphore(value: 0)
writer.finishWriting { sem.signal() }
sem.wait()
if writer.status != .completed { fputs("writer failed: \(String(describing: writer.error))\n", stderr); exit(3) }
fputs("wrote \(frame) frames\n", stderr)
