package com.wolffsmod.waterwildlife.guide;

import com.wolffsmod.waterwildlife.entity.WildAnimal;
import com.wolffsmod.waterwildlife.registry.WildSpecies;

import net.minecraft.server.level.ServerLevel;
import net.minecraft.server.level.ServerPlayer;
import net.minecraft.util.Mth;
import net.minecraft.world.phys.AABB;
import net.minecraft.world.phys.Vec3;

import java.util.HashMap;
import java.util.Map;
import java.util.WeakHashMap;

/** Notices which wild fish a player keeps in view. */
public final class Watching
{
    public static final int INTERVAL = 10;
    /** Looks in a row, so two seconds. */
    private static final int LOOKS = 4;
    private static final double RANGE = 12.0;
    private static final double SPYGLASS_RANGE = 48.0;
    /** Around the middle of the screen, where a player looks. The spyglass shows hardly more than this. */
    private static final double ANGLE = 25.0;
    private static final double SPYGLASS_ANGLE = 6.0;

    /** How many looks in a row each player has seen a species. By species, because in a shoal no fish stays in view for long. */
    private static final Map<ServerPlayer, Map<WildSpecies, Integer>> LOOKS_AT = new WeakHashMap<>();

    private Watching()
    {}

    public static void tick(ServerLevel level)
    {
        for (ServerPlayer player : level.players())
            if ((level.getGameTime() + player.getId()) % INTERVAL == 0)
                look(player);
    }

    public static void look(ServerPlayer player)
    {
        Map<WildSpecies, WildAnimal> inView = player.isSpectator() ? Map.of() : inView(player);
        if (inView.isEmpty())
        {
            LOOKS_AT.remove(player);
            return;
        }
        Map<WildSpecies, Integer> looks = LOOKS_AT.computeIfAbsent(player, key -> new HashMap<>());
        looks.keySet().retainAll(inView.keySet());
        inView.forEach((species, fish) ->
        {
            if (looks.merge(species, 1, Integer::sum) < LOOKS)
                return;
            looks.put(species, 0);
            FieldGuide.watched(player, fish);
        });
    }

    /** Whether something is in this player's view now, and close enough to make out. */
    static boolean sees(ServerPlayer player, WildAnimal fish)
    {
        return !player.isSpectator() && !fish.isHidden() && isInCone(player, fish) && player.hasLineOfSight(fish);
    }

    /** One fish of each species in view. */
    private static Map<WildSpecies, WildAnimal> inView(ServerPlayer player)
    {
        Vec3 eye = player.getEyePosition();
        double range = range(player);
        double width = range * Math.sin(angle(player) * Mth.DEG_TO_RAD);
        AABB view = new AABB(eye, eye.add(player.getLookAngle().scale(range))).inflate(width);
        Map<WildSpecies, WildAnimal> seen = new HashMap<>();
        for (WildAnimal fish : player.level().getEntitiesOfClass(WildAnimal.class, view, fish -> fish.isAlive() && fish.isWild() && !fish.isHidden() && isInCone(player, fish)))
            // The line of sight costs most, and one fish of a shoal is enough.
            if (!seen.containsKey(fish.species()) && player.hasLineOfSight(fish))
                seen.put(fish.species(), fish);
        return seen;
    }

    private static boolean isInCone(ServerPlayer player, WildAnimal fish)
    {
        Vec3 way = fish.getBoundingBox().getCenter().subtract(player.getEyePosition());
        double distance = way.length();
        return distance <= range(player) && way.dot(player.getLookAngle()) >= distance * Math.cos(angle(player) * Mth.DEG_TO_RAD);
    }

    private static double range(ServerPlayer player)
    {
        return player.isScoping() ? SPYGLASS_RANGE : RANGE;
    }

    private static double angle(ServerPlayer player)
    {
        return player.isScoping() ? SPYGLASS_ANGLE : ANGLE;
    }
}
