import type { ProgressData, Recipe } from "../types";

export function RecipePanel({
  recipe,
  progress,
}: {
  recipe: Recipe | null;
  progress: ProgressData | null;
}) {
  if (!recipe) {
    return (
      <section className="panel recipe">
        <header>
          <h2>Recipe</h2>
        </header>
        <p className="muted">
          No recipe loaded. Start the assistant with <code>--recipe recipes/….yaml</code>
        </p>
      </section>
    );
  }

  const completed = new Set(progress?.completed ?? []);
  return (
    <section className="panel recipe">
      <header>
        <h2>{recipe.title}</h2>
        {recipe.servings && <span className="muted">serves {recipe.servings}</span>}
      </header>
      <ul className="ingredients">
        {recipe.ingredients.map((i) => (
          <li key={i.name}>
            {i.name}
            {i.quantity && <span className="muted"> · {i.quantity}</span>}
          </li>
        ))}
      </ul>
      <ol className="steps">
        {recipe.steps.map((s) => {
          const state =
            progress?.current_step === s.id ? "current" : completed.has(s.id) ? "done" : "";
          return (
            <li key={s.id} className={state}>
              <p>{s.instruction}</p>
              {s.duration_s != null && (
                <span className="muted">
                  ~{s.duration_s < 60 ? `${s.duration_s} s` : `${Math.round(s.duration_s / 60)} min`}
                </span>
              )}
            </li>
          );
        })}
      </ol>
    </section>
  );
}
