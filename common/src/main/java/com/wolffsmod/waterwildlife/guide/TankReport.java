package com.wolffsmod.waterwildlife.guide;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.ecology.BreedingNeed;
import com.wolffsmod.waterwildlife.ecology.TankRules;
import com.wolffsmod.waterwildlife.entity.Keeping;
import com.wolffsmod.waterwildlife.entity.WildAnimal;
import com.wolffsmod.waterwildlife.item.FishStacks;
import com.wolffsmod.waterwildlife.platform.WildlifeConfig;
import com.wolffsmod.waterwildlife.world.Tank;
import org.jetbrains.annotations.Nullable;

import net.minecraft.ChatFormatting;
import net.minecraft.network.chat.Component;
import net.minecraft.network.chat.MutableComponent;
import net.minecraft.server.level.ServerLevel;
import net.minecraft.server.level.ServerPlayer;
import net.minecraft.world.entity.projectile.ProjectileUtil;
import net.minecraft.world.level.ClipContext;
import net.minecraft.world.phys.AABB;
import net.minecraft.world.phys.EntityHitResult;
import net.minecraft.world.phys.Vec3;

import java.util.ArrayList;
import java.util.List;
import java.util.Locale;
import java.util.Set;

/** What the field guide says about a kept fish that someone looks at with it: how it fares, and what it needs to breed. */
public final class TankReport
{
    private static final String KEY = "message.waterwildlife.tank.";
    private static final double REACH = 6.0;
    /** Many of them are thinner than a finger. */
    private static final float AIM = 0.15F;

    private TankReport()
    {}

    /** The kept fish in the middle of this player's view, also behind glass, or null. */
    @Nullable
    public static WildAnimal lookedAt(ServerPlayer player)
    {
        Vec3 eye = player.getEyePosition();
        Vec3 end = eye.add(player.getLookAngle().scale(REACH));
        end = player.level().clip(new ClipContext(eye, end, ClipContext.Block.VISUAL, ClipContext.Fluid.NONE, player)).getLocation();
        EntityHitResult hit = ProjectileUtil.getEntityHitResult(player.level(), player, eye, end, new AABB(eye, end).inflate(1.0),
            entity -> entity instanceof WildAnimal fish && fish.isAlive() && !fish.isSettled(), AIM);
        return hit != null && hit.getEntity() instanceof WildAnimal fish ? fish : null;
    }

    public static List<Component> of(WildAnimal fish)
    {
        List<Component> lines = new ArrayList<>();
        if (!(fish.level() instanceof ServerLevel level))
            return lines;
        Keeping keeping = fish.keeping();
        lines.add(age(fish).withStyle(ChatFormatting.YELLOW));
        Tank tank = keeping.look(level);
        if (tank == null || tank.isOpen())
        {
            lines.add(Component.translatable(KEY + (tank == null ? "dry" : "open")).withStyle(ChatFormatting.GRAY));
            return lines;
        }
        Component lack = whatItLacks(fish);
        if (lack != null)
            lines.add(Component.literal("\u2718 ").append(lack).withStyle(ChatFormatting.RED));
        if (!WildlifeConfig.breeding())
            return lines;
        Set<BreedingNeed> missing = keeping.missing(level);
        for (BreedingNeed need : BreedingNeed.values())
        {
            if (!isAskedFor(need))
                continue;
            boolean met = !missing.contains(need);
            // Signs besides the colours, for those who cannot tell green from red.
            lines.add(Component.literal(met ? "\u2714 " : "\u2718 ").append(met ? Component.translatable(KEY + need.id() + ".met") : hint(need, fish, tank, level))
                .withStyle(met ? ChatFormatting.GREEN : ChatFormatting.RED));
        }
        String state = null;
        if (keeping.daysUntilYoung() > 0.0)
            state = "eggs";
        else if (keeping.partner() != null)
            state = "courting";
        if (state != null)
            lines.add(Component.translatable(KEY + state).withStyle(ChatFormatting.AQUA));
        else if (keeping.daysOfRest() > 0.0)
            lines.add(Component.translatable(KEY + "rest", number(keeping.daysOfRest())).withStyle(ChatFormatting.GRAY));
        return lines;
    }

    /** Why a tank is no place for an animal of this length, or null if it is one. */
    @Nullable
    public static Component whatItLacks(WildAnimal fish)
    {
        if (!(fish.level() instanceof ServerLevel level))
            return null;
        Tank tank = fish.keeping().look(level);
        if (tank == null)
            return null;
        String needed = number(fish.keeping().space());
        return switch (fish.keeping().lack(level))
        {
            case NOTHING -> null;
            case STRETCH -> Component.translatable(KEY + "too_narrow", number(Math.ceil(TankRules.stretch(fish.length()) - 1.0E-6)));
            case WATER -> Component.translatable(KEY + "too_small", needed, number(tank.volume()));
            case FREE_WATER -> Component.translatable(KEY + "too_full", needed, number(Math.max(0.0, tank.volume() - fish.keeping().takenByOthers(level, tank))));
        };
    }

    /** How much water there is, and how much of it the animals take up. */
    public static Component water(ServerLevel level, Tank tank)
    {
        return tank.isOpen() ? Component.translatable(KEY + "water.open") : Component.translatable(KEY + "water", number(tank.volume()), number(Keeping.taken(tank.fish(level))));
    }

    private static MutableComponent age(WildAnimal fish)
    {
        Keeping keeping = fish.keeping();
        Component name = fish.getDisplayName();
        Component size = FishStacks.size(fish.biology(), (int) Math.round(fish.length()));
        if (keeping.isGrownUp())
            return Component.translatable(KEY + "grown_up", name, size);
        double days = keeping.daysUntilGrownUp();
        return Double.isInfinite(days) ? Component.translatable(KEY + "young", name, size) : Component.translatable(KEY + "growing", name, size, number(days));
    }

    private static boolean isAskedFor(BreedingNeed need)
    {
        return switch (need)
        {
            case ROOM, COMPANY -> true;
            case PLACE -> WildlifeConfig.breedingNeedsPlace();
            case WARMTH -> WildlifeConfig.breedingNeedsWarmth();
            case FOOD -> WildlifeConfig.breedingNeedsFood();
        };
    }

    private static Component hint(BreedingNeed need, WildAnimal fish, Tank tank, ServerLevel level)
    {
        Keeping keeping = fish.keeping();
        FishBiology biology = fish.biology();
        String key = KEY + need.id() + ".missing";
        return switch (need)
        {
            case ROOM -> Component.translatable(key, number(tank.volume()), number(keeping.taken(level)), number(keeping.spaceForYoung()));
            case COMPANY -> Component.translatable(biology.hasMaleColours() ? key + "_sexes" : key, keeping.company(), keeping.grownUps(tank.fish(level)).size());
            case PLACE -> Component.translatable(key + "." + keeping.breeding().place().name().toLowerCase(Locale.ROOT));
            case WARMTH -> Component.translatable(key + (keeping.compareWarmth() < 0 ? ".cold" : ".warm"));
            case FOOD -> Component.translatable(key + "." + (!keeping.eatsPlants() ? "animal" : keeping.eatsAnimals() ? "both" : "plant"));
        };
    }

    /** One decimal where it matters. */
    private static String number(double value)
    {
        return value < 10.0 && Math.abs(value - Math.rint(value)) > 0.05 ? String.format(Locale.ROOT, "%.1f", value) : String.valueOf(Math.round(value));
    }
}
