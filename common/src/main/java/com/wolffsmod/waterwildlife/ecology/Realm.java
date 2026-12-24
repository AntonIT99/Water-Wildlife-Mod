package com.wolffsmod.waterwildlife.ecology;

import org.jetbrains.annotations.Nullable;

import java.util.Map;
import java.util.Set;

/**
 * The parts of the real world that species are native to. The seas have their own, because the two coasts of
 * one continent share few fish.
 *
 * <p>
 * There are two where most fish differ and the climate alone does not keep them apart. So the North Sea and Morocco
 * share one, but the Arctic and the Antarctic do not. Fresh water follows the fish regions of Leroy et al. (Journal of
 * Biogeography, 2019), and the seas those of Kulbicki et al. (PLOS ONE, 2013) and the Marine Ecoregions of the World.
 *
 * <p>
 * A new one takes over some areas, and the others stay as they are.
 */
public enum Realm
{
    /** To the Urals and the Caucasus, with Asia Minor, Mesopotamia and Iran. */
    EUROPE,
    /** From the Urals to Kamchatka, with Central Asia down to the Aral Sea, but without the Amur. */
    SIBERIA,
    /** From the Amur over Japan and China to the Red River. */
    EAST_ASIA("ASIA"),
    /** From the Indus to Borneo and Bali. */
    SOUTH_ASIA,
    /** East of the Rocky Mountains, to northern Mexico. */
    EASTERN_NORTH_AMERICA("NORTH_AMERICA"),
    /** From the Rocky Mountains to the Pacific, with Alaska. */
    WESTERN_NORTH_AMERICA,
    /** With Central America up to southern Mexico. */
    SOUTH_AMERICA,
    /** With the Nile, the Levant and Arabia. */
    AFRICA,
    /** The waters around Lakes Victoria, Tanganyika and Malawi, whose cichlids live nowhere else. */
    EAST_AFRICA,
    /** Australia and New Guinea. */
    OCEANIA,

    /** With the North Sea and the Baltic. */
    EASTERN_ATLANTIC,
    /** With the Black Sea. Neither icy nor tropical. */
    MEDITERRANEAN(0.4, 0.9),
    /** With the Caribbean. */
    WESTERN_ATLANTIC,
    /** With the Gulf of Aden and the coasts of Arabia. */
    RED_SEA(0.9, Climate.HOTTEST),
    /** The Indian Ocean and the western and central Pacific, as far as they are warm. */
    INDO_PACIFIC(0.6, Climate.HOTTEST),
    /** From Alaska to Chile. */
    EASTERN_PACIFIC,
    /** The cool coasts from the East China Sea over Japan to Kamchatka. */
    NORTHWEST_PACIFIC(Climate.COLDEST, 0.65),
    /** The cool coasts of Australia, with Tasmania and New Zealand. */
    SOUTHERN_AUSTRALIA(Climate.COLDEST, 0.65),
    /** With the Barents Sea and Hudson Bay. */
    ARCTIC(Climate.COLDEST, 0.35),
    /** Around Antarctica. */
    SOUTHERN_OCEAN(Climate.COLDEST, 0.35);

    /** Those next to each other, or with the most fish in common, each pair once. */
    private static final Map<Realm, Set<Realm>> NEAR = Map.ofEntries(Map.entry(EUROPE, Set.of(SIBERIA)), Map.entry(SIBERIA, Set.of(EAST_ASIA)), Map.entry(EAST_ASIA, Set.of(SOUTH_ASIA)),
        Map.entry(EASTERN_NORTH_AMERICA, Set.of(WESTERN_NORTH_AMERICA)), Map.entry(AFRICA, Set.of(EAST_AFRICA)), Map.entry(OCEANIA, Set.of(SOUTH_ASIA)),
        Map.entry(EASTERN_ATLANTIC, Set.of(MEDITERRANEAN, WESTERN_ATLANTIC, ARCTIC)), Map.entry(WESTERN_ATLANTIC, Set.of(ARCTIC)),
        Map.entry(INDO_PACIFIC, Set.of(RED_SEA, NORTHWEST_PACIFIC, SOUTHERN_AUSTRALIA)), Map.entry(NORTHWEST_PACIFIC, Set.of(EASTERN_PACIFIC)), Map.entry(SOUTHERN_AUSTRALIA, Set.of(SOUTHERN_OCEAN)));

    /** The seas on whose shores each land lies, with those its rivers flow into. The Black Sea counts as Mediterranean. */
    private static final Map<Realm, Set<Realm>> SHORES = Map.of(EUROPE, Set.of(EASTERN_ATLANTIC, MEDITERRANEAN, ARCTIC), SIBERIA, Set.of(ARCTIC, NORTHWEST_PACIFIC), EAST_ASIA,
        Set.of(NORTHWEST_PACIFIC, INDO_PACIFIC), SOUTH_ASIA, Set.of(INDO_PACIFIC), EASTERN_NORTH_AMERICA, Set.of(WESTERN_ATLANTIC, ARCTIC), WESTERN_NORTH_AMERICA, Set.of(EASTERN_PACIFIC, ARCTIC),
        SOUTH_AMERICA, Set.of(WESTERN_ATLANTIC, EASTERN_PACIFIC, SOUTHERN_OCEAN), AFRICA, Set.of(EASTERN_ATLANTIC, MEDITERRANEAN, RED_SEA, INDO_PACIFIC), EAST_AFRICA, Set.of(INDO_PACIFIC), OCEANIA,
        Set.of(INDO_PACIFIC, SOUTHERN_AUSTRALIA, SOUTHERN_OCEAN));

    private final String key;
    private final double minTemperature;
    private final double maxTemperature;

    Realm()
    {
        this(Climate.COLDEST, Climate.HOTTEST);
    }

    /** For the largest part of one that was divided, so that existing worlds keep it where it was. */
    Realm(String formerName)
    {
        this(formerName, Climate.COLDEST, Climate.HOTTEST);
    }

    /** The climate is that of {@link Habitat}. It keeps a fish of many seas from carrying a realm to where it cannot be. */
    Realm(double minTemperature, double maxTemperature)
    {
        this(null, minTemperature, maxTemperature);
    }

    Realm(@Nullable String formerName, double minTemperature, double maxTemperature)
    {
        this.key = formerName == null ? name() : formerName;
        this.minTemperature = minTemperature;
        this.maxTemperature = maxTemperature;
    }

    /** Must never change: with the world's seed it decides where the realm lies, and worlds save it. */
    public String key()
    {
        return this.key;
    }

    public boolean isSea()
    {
        return ordinal() >= EASTERN_ATLANTIC.ordinal();
    }

    /** Whether it has waters of this climate at all. */
    public boolean has(double temperature)
    {
        return temperature >= this.minTemperature && temperature <= this.maxTemperature;
    }

    /** Whether any climate in this range occurs there. */
    public boolean has(double minTemperature, double maxTemperature)
    {
        return maxTemperature >= this.minTemperature && minTemperature <= this.maxTemperature;
    }

    /** The seas beside this land. Empty for a sea. */
    public Set<Realm> shores()
    {
        return SHORES.getOrDefault(this, Set.of());
    }

    public boolean isNear(Realm other)
    {
        return NEAR.getOrDefault(this, Set.of()).contains(other) || NEAR.getOrDefault(other, Set.of()).contains(this);
    }

    /** Constants of the enum itself are not there yet when its values are made. */
    private static final class Climate
    {
        private static final double COLDEST = Double.NEGATIVE_INFINITY;
        private static final double HOTTEST = Double.POSITIVE_INFINITY;
    }
}
