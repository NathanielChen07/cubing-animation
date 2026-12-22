import AVFoundation
import AppKit
let url = URL(fileURLWithPath: CommandLine.arguments[1])
let asset = AVURLAsset(url: url)
let sem = DispatchSemaphore(value: 0)
Task {
    let d = try await asset.load(.duration)
    let tracks = try await asset.loadTracks(withMediaType: .video)
    let size = try await tracks[0].load(.naturalSize)
    let au = try await asset.loadTracks(withMediaType: .audio)
    print("duration", d.seconds, "size", size, "audio tracks", au.count)
    let gen = AVAssetImageGenerator(asset: asset)
    gen.requestedTimeToleranceBefore = .zero; gen.requestedTimeToleranceAfter = .zero
    for t in [46.2, 46.9, 47.8, 49.5] {
        let (img, _) = try await gen.image(at: CMTime(seconds: t, preferredTimescale: 600))
        let rep = NSBitmapImageRep(cgImage: img)
        try rep.representation(using: .png, properties: [:])!.write(to: URL(fileURLWithPath: "chk_\(Int(t*10)).png"))
    }
    sem.signal()
}
sem.wait()
