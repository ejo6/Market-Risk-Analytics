/** Blue for moving together, red for offsetting, stronger the further from 0. */
export function Correlations({ symbols, matrix }: { symbols: string[]; matrix: number[][] }) {
  return (
    <div className="scroll">
      <table className="correlations">
        <thead>
          <tr>
            <td />
            {symbols.map((s) => <th key={s} scope="col">{s}</th>)}
          </tr>
        </thead>
        <tbody>
          {symbols.map((row, i) => (
            <tr key={row}>
              <th scope="row">{row}</th>
              {symbols.slice(0, i + 1).map((column, j) => {
                const value = matrix[i]![j]!;
                const pole = value < 0 ? "var(--negative)" : "var(--positive)";
                return (
                  <td key={column} style={{ background: i === j ? undefined : `color-mix(in oklab, ${pole} ${Math.abs(value) * 60}%, var(--neutral))` }}>
                    {i === j ? "1" : value.toFixed(2).replace("-", "−")}
                  </td>
                );
              })}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
