import cv2
import numpy as np
from multiprocessing import Process, Queue
import queue
import time
from MainV13_YOLO_MULTI_LIVE_VIDEO import run, DISPLAY_W, DISPLAY_H


def camera_worker(video_source, camera_name, frame_queue):
    try:
        for frame in run(video_source, camera_name=camera_name, return_frames=True):
            if frame_queue.full():
                try:
                    frame_queue.get_nowait()
                except queue.Empty:
                    pass
            frame_queue.put(frame)
    except Exception as e:
        print(f"[{camera_name}] Worker error:", e)
    finally:
        frame_queue.put(None)
        print(f"[{camera_name}] Worker exiting.")


def build_mosaic(frames, tile_w, tile_h, names):
    cols = 3
    rows = 2
    mosaic = np.zeros((rows * tile_h, cols * tile_w, 3), dtype=np.uint8)

    for i, frame in enumerate(frames):
        row = i // cols
        col = i % cols
        y0 = row * tile_h
        x0 = col * tile_w

        if frame is not None:
            tile = cv2.resize(frame, (tile_w, tile_h))
        else:
            tile = np.zeros((tile_h, tile_w, 3), dtype=np.uint8)

        # Put tile into mosaic
        mosaic[y0:y0 + tile_h, x0:x0 + tile_w] = tile

        # Label the tile with camera name
        label = names[i]
        cv2.putText(
            mosaic,
            label,
            (x0 + 10, y0 + 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 255),
            2,
            cv2.LINE_AA,
        )

    return mosaic


def main():
    # ----------------------------
    # DEFINE YOUR 6 SOURCES HERE
    # ----------------------------
    # These can be:
    #  - integers (0,1,2,...) for webcams
    #  - strings for file paths
    #  - strings for RTSP URLs
    sources = [
        "Sample_Videos/Blob1.mp4",
        "Sample_Videos/Blob3.mp4",
        "Sample_Videos/Blob7.mp4",
        "Sample_Videos/Blob8.mp4",
        "Sample_Videos/Blob5.mp4",
        "Sample_Videos/Blob6.mp4",
    ]

    # If you have fewer than 6 cameras, just shorten the list.
    num_cams = min(6, len(sources))
    sources = sources[:num_cams]

    camera_names = [f"Camera_{i+1}" for i in range(num_cams)]

    # Queues and processes
    queues = []
    processes = []
    finished = [False] * num_cams
    last_frames = [None] * num_cams

    # Reasonable queue size so we don't fill RAM
    max_queue_size = 2

    for src, name in zip(sources, camera_names):
        q = Queue(maxsize=max_queue_size)
        p = Process(target=camera_worker, args=(src, name, q), daemon=True)
        p.start()
        queues.append(q)
        processes.append(p)
        print(f"[Launcher] Started {name} with source: {src}")

    tile_w, tile_h = DISPLAY_W, DISPLAY_H

    cv2.namedWindow("Multi-Camera View", cv2.WINDOW_NORMAL)

    try:
        while True:
            all_finished = True

            for idx, q in enumerate(queues):
                if finished[idx]:
                    continue

                try:
                    item = q.get_nowait()
                except queue.Empty:
                    all_finished = False
                    continue

                # Sentinel: worker is done
                if item is None:
                    finished[idx] = True
                    print(f"[Launcher] {camera_names[idx]} finished.")
                else:
                    last_frames[idx] = item
                    all_finished = False

            # Build mosaic from last available frames
            mosaic = build_mosaic(last_frames, tile_w, tile_h, camera_names)
            cv2.imshow("Multi-Camera View", mosaic)

            key = cv2.waitKey(1) & 0xFF
            if key == 27:  # ESC
                print("[Launcher] ESC pressed, stopping...")
                break

            if all_finished:
                print("[Launcher] All cameras finished.")
                break

            # Small sleep to avoid maxing CPU
            time.sleep(0.01)

    finally:
        for p in processes:
            if p.is_alive():
                p.terminate()
        for p in processes:
            p.join(timeout=1.0)

        cv2.destroyAllWindows()
        print("[Launcher] Shutdown complete.")


if __name__ == "__main__":
    main()
