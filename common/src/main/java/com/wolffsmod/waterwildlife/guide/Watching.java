package com.wolffsmod.waterwildlife.guide;

import com.wolffsmod.waterwildlife.diving.DivingMaskItem;
import com.wolffsmod.waterwildlife.entity.WildAnimal;
import com.wolffsmod.waterwildlife.platform.BodyPart;
import com.wolffsmod.waterwildlife.registry.WildSpecies;
import org.jetbrains.annotations.Nullable;

import net.minecraft.server.level.ServerLevel;
import net.minecraft.server.level.ServerPlayer;
import net.minecraft.util.Mth;
import net.minecraft.world.entity.Entity;
import net.minecraft.world.entity.projectile.ProjectileUtil;
import net.minecraft.world.level.ClipContext;
import net.minecraft.world.phys.AABB;
import net.minecraft.world.phys.EntityHitResult;
import net.minecraft.world.phys.Vec3;

import java.util.HashMap;
import java.util.Map;
import java.util.WeakHashMap;
import java.util.function.Predicate;

/** Notices which wild fish a player keeps in view. */
public final class Watching
{
    public static final int INTERVAL = 10;
    /** Looks in a row, so two seconds. */
    private static final int LOOKS = 4;
    private static final double RANGE = 12.0;
    /** Through a mask everything under water looks a quarter nearer. */
    private static final double MASK_RANGE = RANGE / 0.75;
    private static final double SPYGLASS_RANGE = 48.0;
    /** Around the middle of the screen, where a player looks. The spyglass shows hardly more than this. */
    private static final double ANGLE = 25.0;
    private static final double SPYGLASS_ANGLE = 6.0;
    /** The middle of the longest animals may be so many blocks from the part in view, and they are seen from so much farther away. */
    private static final double WHALE = 32.0;

    /** How far away an animal can be pointed at. */
    private static final double REACH = 6.0;
    /** Many of them are thinner than a finger. */
    private static final float AIM = 0.15F;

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

    /** The animal in the middle of this player's view, also behind glass, or null. */
    @Nullable
    public static WildAnimal lookedAt(ServerPlayer player, Predicate<WildAnimal> wanted)
    {
        Vec3 eye = player.getEyePosition();
        Vec3 end = eye.add(player.getLookAngle().scale(REACH));
        end = player.level().clip(new ClipContext(eye, end, ClipContext.Block.VISUAL, ClipContext.Fluid.NONE, player)).getLocation();
        EntityHitResult hit = ProjectileUtil.getEntityHitResult(player.level(), player, eye, end, new AABB(eye, end).inflate(1.0),
            entity -> animalOf(entity) instanceof WildAnimal animal && animal.isAlive() && wanted.test(animal), AIM);
        return hit != null && animalOf(hit.getEntity()) instanceof WildAnimal animal ? animal : null;
    }

    /** The whole animal, if this is only a part of a very long one. */
    private static Entity animalOf(Entity entity)
    {
        return entity instanceof BodyPart part ? part.getParent() : entity;
    }

    /** One fish of each species in view. */
    private static Map<WildSpecies, WildAnimal> inView(ServerPlayer player)
    {
        Vec3 eye = player.getEyePosition();
        double range = range(player);
        double width = range * Math.sin(angle(player) * Mth.DEG_TO_RAD);
        AABB view = new AABB(eye, eye.add(player.getLookAngle().scale(range))).inflate(Math.max(width, WHALE));
        Map<WildSpecies, WildAnimal> seen = new HashMap<>();
        for (WildAnimal fish : player.level().getEntitiesOfClass(WildAnimal.class, view, fish -> fish.isAlive() && fish.isWild() && !fish.isHidden() && isInCone(player, fish)))
            // The line of sight costs most, and one fish of a shoal is enough.
            if (!seen.containsKey(fish.species()) && player.hasLineOfSight(fish))
                seen.put(fish.species(), fish);
        return seen;
    }

    private static boolean isInCone(ServerPlayer player, WildAnimal fish)
    {
        if (!fish.isMultipartEntity())
            return isInCone(player, fish.getBoundingBox().getCenter(), range(player));
        // Whoever looks at the head of a whale has its middle far beside the view. It is also made out from farther away.
        for (Entity part : fish.getParts())
            if (isInCone(player, part.getBoundingBox().getCenter(), range(player) + fish.bodyLength()))
                return true;
        return false;
    }

    private static boolean isInCone(ServerPlayer player, Vec3 point, double range)
    {
        Vec3 way = point.subtract(player.getEyePosition());
        double distance = way.length();
        return distance <= range && way.dot(player.getLookAngle()) >= distance * Math.cos(angle(player) * Mth.DEG_TO_RAD);
    }

    private static double range(ServerPlayer player)
    {
        if (player.isScoping())
            return SPYGLASS_RANGE;
        return DivingMaskItem.helps(player) ? MASK_RANGE : RANGE;
    }

    private static double angle(ServerPlayer player)
    {
        return player.isScoping() ? SPYGLASS_ANGLE : ANGLE;
    }
}
