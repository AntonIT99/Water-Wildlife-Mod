package com.wolffsmod.waterwildlife.ecology;

import java.util.Arrays;
import java.util.List;

/** The climates of {@link Habitat}'s temperatures, for people who do not think in biome temperatures. */
public enum Climate
{
    /** A typical temperature of each, on land and at sea. Vanilla knows no lukewarm land, and no sea hotter than warm. */
    FROZEN(0.0, 0.0), COLD(0.25, 0.25), TEMPERATE(0.8, 0.5), LUKEWARM(Double.NaN, 0.75), WARM(1.2, 1.0), HOT(2.0, Double.NaN);

    private final double land;
    private final double sea;

    Climate(double land, double sea)
    {
        this.land = land;
        this.sea = sea;
    }

    /** From the coldest to the warmest that suits a habitat. A species of both waters is judged by the sea. */
    public static List<Climate> of(Habitat habitat)
    {
        boolean salt = habitat.abundance().keySet().stream().anyMatch(WaterKind::isSalt);
        return Arrays.stream(values()).filter(climate ->
        {
            double temperature = salt ? climate.sea : climate.land;
            // Never true for NaN.
            return temperature >= habitat.minTemperature() && temperature <= habitat.maxTemperature();
        }).toList();
    }
}
