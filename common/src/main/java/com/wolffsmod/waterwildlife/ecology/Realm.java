package com.wolffsmod.waterwildlife.ecology;

import org.jetbrains.annotations.Nullable;

import java.util.Map;
import java.util.Set;
import java.util.stream.Collectors;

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
 * A new one takes over some areas, and the others stay as they are. Smaller parts of the world with fish of their own that have none here,
 * such as Madagascar, belong to a larger one. {@code docs/regions.md} lists them.
 */
public enum Realm
{
    /** To the Urals and the Caucasus, with Asia Minor, Mesopotamia and Iran. */
    EUROPE,
    /** From the Urals to Kamchatka, with Central Asia down to the Aral Sea, but without the Amur. */
    SIBERIA,
    /** From the Amur over Japan and China to the Red River. */
    EAST_ASIA("ASIA"),
    /** From the Indus to the Irrawaddy, with Sri Lanka and the southern slopes of the Himalaya. */
    SOUTH_ASIA,
    /** From the Salween over the Mekong to Borneo, Bali and the Philippines. */
    SOUTHEAST_ASIA,
    /** East of the Rocky Mountains, to northern Mexico. */
    EASTERN_NORTH_AMERICA("NORTH_AMERICA"),
    /** From the Rocky Mountains to the Pacific, with Alaska. */
    WESTERN_NORTH_AMERICA,
    /** From southern Mexico to Panama, with the islands of the Caribbean. */
    CENTRAL_AMERICA,
    /** From Colombia to Tierra del Fuego, with Trinidad. */
    SOUTH_AMERICA,
    /** With the Nile, the Levant, Arabia and Madagascar. */
    AFRICA,
    /** The waters around Lakes Victoria, Tanganyika and Malawi, whose cichlids live nowhere else. */
    EAST_AFRICA,
    /** Australia and New Guinea. */
    OCEANIA,

    /** With the North Sea and the Baltic. */
    EASTERN_ATLANTIC,
    /** With the Black Sea. Neither icy nor tropical. */
    MEDITERRANEAN(0.4, 0.9),
    /** From Canada over the Caribbean to southern Brazil. */
    WESTERN_ATLANTIC,
    /** From Africa to the Andaman Sea and the outer shores of Sumatra and Java, as far as it is warm. */
    INDIAN_OCEAN(0.6, Climate.HOTTEST),
    /** With the Gulf of Aden and the coasts of Arabia. */
    RED_SEA(0.9, Climate.HOTTEST),
    /** The warm western and central Pacific, from the Gulf of Thailand and tropical Australia to Hawaii and Polynesia. */
    WESTERN_PACIFIC("INDO_PACIFIC", 0.6, Climate.HOTTEST),
    /** The cool coasts from the East China Sea over Japan to Kamchatka. */
    NORTHWEST_PACIFIC(Climate.COLDEST, 0.65),
    /** From Alaska to Ecuador. */
    EASTERN_PACIFIC,
    /** The cool coasts of Australia, with Tasmania and New Zealand. */
    SOUTHERN_AUSTRALIA(Climate.COLDEST, 0.65),
    /** The cool coasts from Peru around Cape Horn to Uruguay. */
    SOUTHERN_SOUTH_AMERICA(0.1, 0.65),
    /** With the Barents Sea and Hudson Bay. */
    ARCTIC(Climate.COLDEST, 0.35),
    /** Around Antarctica. */
    SOUTHERN_OCEAN(Climate.COLDEST, 0.35);

    /** Those next to each other, or with the most fish in common, each pair once. */
    private static final Map<Realm, Set<Realm>> NEAR = Map.ofEntries(Map.entry(EUROPE, Set.of(SIBERIA)), Map.entry(SIBERIA, Set.of(EAST_ASIA)),
        Map.entry(EAST_ASIA, Set.of(SOUTH_ASIA, SOUTHEAST_ASIA)), Map.entry(SOUTHEAST_ASIA, Set.of(SOUTH_ASIA, OCEANIA)), Map.entry(EASTERN_NORTH_AMERICA, Set.of(WESTERN_NORTH_AMERICA)),
        Map.entry(CENTRAL_AMERICA, Set.of(SOUTH_AMERICA)), Map.entry(AFRICA, Set.of(EAST_AFRICA)), Map.entry(EASTERN_ATLANTIC, Set.of(MEDITERRANEAN, WESTERN_ATLANTIC, ARCTIC)),
        Map.entry(WESTERN_ATLANTIC, Set.of(ARCTIC)), Map.entry(INDIAN_OCEAN, Set.of(RED_SEA, WESTERN_PACIFIC)), Map.entry(WESTERN_PACIFIC, Set.of(NORTHWEST_PACIFIC, SOUTHERN_AUSTRALIA)),
        Map.entry(NORTHWEST_PACIFIC, Set.of(EASTERN_PACIFIC)), Map.entry(SOUTHERN_AUSTRALIA, Set.of(SOUTHERN_OCEAN)),
        Map.entry(SOUTHERN_SOUTH_AMERICA, Set.of(EASTERN_PACIFIC, SOUTHERN_AUSTRALIA, SOUTHERN_OCEAN)));

    /** The seas on whose shores each land lies, with those its rivers flow into. The Black Sea counts as Mediterranean. */
    private static final Map<Realm, Set<Realm>> SHORES = Map.ofEntries(Map.entry(EUROPE, Set.of(EASTERN_ATLANTIC, MEDITERRANEAN, ARCTIC)), Map.entry(SIBERIA, Set.of(ARCTIC, NORTHWEST_PACIFIC)),
        Map.entry(EAST_ASIA, Set.of(NORTHWEST_PACIFIC, WESTERN_PACIFIC)), Map.entry(SOUTH_ASIA, Set.of(INDIAN_OCEAN)), Map.entry(SOUTHEAST_ASIA, Set.of(WESTERN_PACIFIC, INDIAN_OCEAN)),
        Map.entry(EASTERN_NORTH_AMERICA, Set.of(WESTERN_ATLANTIC, ARCTIC)), Map.entry(WESTERN_NORTH_AMERICA, Set.of(EASTERN_PACIFIC, ARCTIC)),
        Map.entry(CENTRAL_AMERICA, Set.of(WESTERN_ATLANTIC, EASTERN_PACIFIC)), Map.entry(SOUTH_AMERICA, Set.of(WESTERN_ATLANTIC, EASTERN_PACIFIC, SOUTHERN_SOUTH_AMERICA, SOUTHERN_OCEAN)),
        Map.entry(AFRICA, Set.of(EASTERN_ATLANTIC, MEDITERRANEAN, RED_SEA, INDIAN_OCEAN)), Map.entry(EAST_AFRICA, Set.of(INDIAN_OCEAN)),
        Map.entry(OCEANIA, Set.of(WESTERN_PACIFIC, SOUTHERN_AUSTRALIA, SOUTHERN_OCEAN)));

    /** Up to where the sea beside South America is that of its south. What the Atlantic and the Pacific have in such a climate lives in the north. */
    private static final double COOL = 0.65;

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

    /** The seas beside this land where they have this climate. Empty for a sea. */
    public Set<Realm> shores(double temperature)
    {
        return SHORES.getOrDefault(this, Set.of()).stream().filter(sea -> sea.has(temperature) && (this != SOUTH_AMERICA || temperature > COOL || sea != WESTERN_ATLANTIC && sea != EASTERN_PACIFIC))
            .collect(Collectors.toUnmodifiableSet());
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
