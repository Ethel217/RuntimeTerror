document.addEventListener("DOMContentLoaded", () => {
  const button = document.querySelector("#match-btn"); // Ensure the button has this ID
  if (button) {
    button.addEventListener("click", (e) => {
      e.preventDefault(); 
      window.location.href = "/match";
      console.log("Navigating to /match");
    });
  }
});