// Combine a silent MP4 video and an audio file into one MP4 (no re-encode).
// usage: mux <video.mp4> <audio.m4a> <out.mp4>
import AVFoundation
import Foundation

let a = CommandLine.arguments
guard a.count == 4 else { fputs("usage: mux video audio out\n", stderr); exit(1) }
let sem = DispatchSemaphore(value: 0)
Task {
    do {
        let v = AVURLAsset(url: URL(fileURLWithPath: a[1]))
        let s = AVURLAsset(url: URL(fileURLWithPath: a[2]))
        let comp = AVMutableComposition()
        let vt = try await v.loadTracks(withMediaType: .video)[0]
        let at = try await s.loadTracks(withMediaType: .audio)[0]
        let vdur = try await v.load(.duration)
        let adur = try await s.load(.duration)
        let cv = comp.addMutableTrack(withMediaType: .video, preferredTrackID: kCMPersistentTrackID_Invalid)!
        try cv.insertTimeRange(CMTimeRange(start: .zero, duration: vdur), of: vt, at: .zero)
        let ca = comp.addMutableTrack(withMediaType: .audio, preferredTrackID: kCMPersistentTrackID_Invalid)!
        try ca.insertTimeRange(CMTimeRange(start: .zero, duration: CMTimeMinimum(vdur, adur)), of: at, at: .zero)
        let out = URL(fileURLWithPath: a[3])
        try? FileManager.default.removeItem(at: out)
        let ex = AVAssetExportSession(asset: comp, presetName: AVAssetExportPresetPassthrough)!
        try await ex.export(to: out, as: .mp4)
        print("muxed", a[3])
    } catch {
        fputs("mux failed: \(error)\n", stderr); exit(2)
    }
    sem.signal()
}
sem.wait()
