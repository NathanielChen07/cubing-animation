// Print duration / size / track counts of a movie, and optionally save frames as PNG.
// usage: probe <movie.mp4> [out_prefix t1 t2 ...]
import AVFoundation
import AppKit
let args = CommandLine.arguments
let url = URL(fileURLWithPath: args[1])
let asset = AVURLAsset(url: url)
let sem = DispatchSemaphore(value: 0)
Task {
    do {
        let d = try await asset.load(.duration)
        let tracks = try await asset.loadTracks(withMediaType: .video)
        let size = try await tracks[0].load(.naturalSize)
        let au = try await asset.loadTracks(withMediaType: .audio)
        print("duration", d.seconds, "width", Int(size.width), "height", Int(size.height), "audio_tracks", au.count)
        if args.count > 3 {
            let gen = AVAssetImageGenerator(asset: asset)
            gen.requestedTimeToleranceBefore = .zero; gen.requestedTimeToleranceAfter = .zero
            for s in args[3...] {
                let t = Double(s)!
                let (img, _) = try await gen.image(at: CMTime(seconds: t, preferredTimescale: 600))
                let rep = NSBitmapImageRep(cgImage: img)
                try rep.representation(using: .png, properties: [:])!.write(to: URL(fileURLWithPath: "\(args[2])\(s).png"))
            }
        }
    } catch { fputs("probe failed: \(error)\n", stderr); exit(1) }
    sem.signal()
}
sem.wait()
