const form = document.querySelector("#training-form");

if (form) {
  const target = document.querySelector("#target");
  const inputs = [...form.querySelectorAll('[name="features"]')];
  let previous = target.value;
  const markTarget = () => {
    for (const input of inputs) {
      if (input.value === previous && previous !== target.value) input.checked = true;
      input.disabled = input.value === target.value;
    }
    previous = target.value;
  };
  markTarget();
  target.addEventListener("change", markTarget);
  form.addEventListener("submit", () => {
    document.querySelector("#train").disabled = true;
    document.querySelector("#training-status").textContent = "Выполняется обучение. Эта операция может занять несколько минут.";
  });
}
