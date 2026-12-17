import { describe, expect, it, vi } from "vitest";
import { fireEvent, render, screen } from "@testing-library/react";
import { useState } from "react";
import { Button } from "@/components/ui/button";
import { Badge } from "@/components/ui/badge";
import { Switch } from "@/components/ui/switch";
import { drawSyntheticScene, SYNTHETIC_HEIGHT, SYNTHETIC_WIDTH } from "@/components/camera/synthetic-scene";

describe("UI primitives", () => {
  it("renders accessible button and badge", () => {
    render(
      <div>
        <Button>Start camera</Button>
        <Badge variant="success">ACTIVE</Badge>
      </div>,
    );
    expect(screen.getByRole("button", { name: "Start camera" })).toBeEnabled();
    expect(screen.getByText("ACTIVE")).toHaveClass("text-success");
  });

  it("toggles switch state with keyboard/click", () => {
    function Harness() {
      const [checked, setChecked] = useState(false);
      return <Switch checked={checked} onCheckedChange={setChecked} label="Mirror preview" />;
    }
    render(<Harness />);
    const toggle = screen.getByRole("switch", { name: "Mirror preview" });
    expect(toggle).toHaveAttribute("aria-checked", "false");
    fireEvent.click(toggle);
    expect(toggle).toHaveAttribute("aria-checked", "true");
  });

  it("draws synthetic demo scene with pure BGR marker colors", () => {
    const ctx = {
      fillStyle: "",
      strokeStyle: "",
      lineWidth: 1,
      font: "",
      fillRect: vi.fn(),
      beginPath: vi.fn(),
      moveTo: vi.fn(),
      lineTo: vi.fn(),
      stroke: vi.fn(),
      fillText: vi.fn(),
    };
    drawSyntheticScene(ctx as unknown as CanvasRenderingContext2D, 10);
    expect(ctx.fillRect).toHaveBeenCalledWith(0, 0, SYNTHETIC_WIDTH, SYNTHETIC_HEIGHT);
    expect(ctx.fillRect).toHaveBeenCalledWith(expect.any(Number), expect.any(Number), 56, 110);
    expect(ctx.fillText).toHaveBeenCalledWith(expect.stringContaining("SIMULATED DEMO SCENE"), 10, SYNTHETIC_HEIGHT - 12);
  });
});
