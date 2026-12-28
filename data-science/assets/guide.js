// 動画の下のボタンで、その場面へ移動する。再生中の場面には印を付ける。
document.querySelectorAll(".movie").forEach((movie) => {
  const video = movie.querySelector("video");
  const buttons = [...movie.querySelectorAll("button[data-t]")];
  buttons.forEach((button) => button.addEventListener("click", () => {
    video.currentTime = Number(button.dataset.t) + 0.05;
    video.play();
  }));
  video.addEventListener("timeupdate", () => {
    const now = buttons.filter((b) => Number(b.dataset.t) <= video.currentTime).pop();
    buttons.forEach((b) => b.setAttribute("aria-current", String(b === now)));
  });
  // 同時に複数の動画が動かないようにする
  video.addEventListener("play", () => document.querySelectorAll("video").forEach((v) => v !== video && v.pause()));
});
