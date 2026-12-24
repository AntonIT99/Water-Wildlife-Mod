package com.wolffsmod.waterwildlife.fishing;

import com.wolffsmod.waterwildlife.ecology.BaitDraw;
import com.wolffsmod.waterwildlife.entity.WildFish;
import com.wolffsmod.waterwildlife.guide.FieldGuide;
import com.wolffsmod.waterwildlife.item.FishStacks;
import com.wolffsmod.waterwildlife.platform.FishingLoot;
import com.wolffsmod.waterwildlife.platform.WildlifeConfig;
import com.wolffsmod.waterwildlife.registry.WildSpecies;
import com.wolffsmod.waterwildlife.world.OtherAquatics;
import com.wolffsmod.waterwildlife.world.WildlifeSpawner;
import org.jetbrains.annotations.Nullable;

import net.minecraft.core.BlockPos;
import net.minecraft.server.level.ServerLevel;
import net.minecraft.server.level.ServerPlayer;
import net.minecraft.tags.ItemTags;
import net.minecraft.util.RandomSource;
import net.minecraft.world.entity.projectile.FishingHook;
import net.minecraft.world.item.ItemStack;
import net.minecraft.world.level.storage.loot.LootContext;
import net.minecraft.world.level.storage.loot.LootTable;
import net.minecraft.world.level.storage.loot.parameters.LootContextParams;
import net.minecraft.world.phys.Vec3;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

/** Turns what vanilla's fishing gives into what lives in the water. */
public final class Catches
{
    /** Vanilla's weights, and how luck shifts them. */
    private static final double JUNK = 10.0;
    private static final double TREASURE = 5.0;
    private static final double LUCK = 2.0;
    /** Where species of this mod live, this part of the drawn fish is still vanilla's. */
    private static final double VANILLA_FISH = 0.5;

    private Catches()
    {}

    /** Called with everything that comes from vanilla's fishing table, by a rod or by another mod's machine. */
    public static List<ItemStack> replace(List<ItemStack> loot, LootContext context)
    {
        FishingHook hook = context.getParamOrNull(LootContextParams.THIS_ENTITY) instanceof FishingHook bobber ? bobber : null;
        Bait bait = hook == null ? null : Angling.of(hook);
        if (bait != null)
        {
            WildFish fish = bait.land();
            if (fish != null)
            {
                WildlifeSpawner.taken(fish);
                if (hook.getPlayerOwner() instanceof ServerPlayer angler)
                    FieldGuide.hooked(angler, fish);
                return List.of(FishStacks.of(fish.species(), fish.length(), fish.variant()));
            }
        }
        if (loot.stream().noneMatch(stack -> stack.is(ItemTags.FISHES)))
            return loot;
        if (bait != null && bait.isRefused())
            return somethingElse(context, hook.isOpenWaterFishing());
        Vec3 origin = context.getParamOrNull(LootContextParams.ORIGIN);
        if (origin == null)
            return loot;
        ServerPlayer angler = hook != null && hook.getPlayerOwner() instanceof ServerPlayer player ? player : null;
        return drawFromWater(loot, context.getLevel(), BlockPos.containing(origin), context.getRandom(), angler);
    }

    /** Fish swam about the bait and none took it, so this one is no fish. */
    private static List<ItemStack> somethingElse(LootContext context, boolean openWater)
    {
        double junk = Math.max(0.0, JUNK - LUCK * context.getLuck());
        double treasure = openWater ? Math.max(0.0, TREASURE + LUCK * context.getLuck()) : 0.0;
        LootTable table = context.getRandom().nextDouble() * (junk + treasure) < treasure ? FishingLoot.treasure(context.getLevel()) : FishingLoot.junk(context.getLevel());
        List<ItemStack> found = new ArrayList<>();
        // Raw, or this method would be called once more for the inner table.
        table.getRandomItemsRaw(context, found::add);
        return found;
    }

    /** How likely each species that lives here is to bite, as long as the water is as full as usual. */
    private static Map<WildSpecies, Double> chances(ServerLevel level, BlockPos pos)
    {
        Map<WildSpecies, Double> chances = BaitDraw.chances(WildlifeSpawner.of(level).communityAt(level, pos), species -> species.biology().activity().isResting(level));
        chances.keySet().removeIf(species -> species.biology().isSpared());
        return chances;
    }

    /** How full the water at a bobber is of what could bite there: 1 is as full as usual. */
    static double level(ServerLevel level, BlockPos pos)
    {
        Map<WildSpecies, Double> chances = chances(level, pos);
        Map<WildSpecies, Double> levels = new HashMap<>();
        chances.keySet().forEach(species -> levels.put(species, WildlifeSpawner.of(level).levelAt(level, pos, species)));
        return BaitDraw.level(chances, levels);
    }

    private static List<ItemStack> drawFromWater(List<ItemStack> loot, ServerLevel level, BlockPos pos, RandomSource random, @Nullable ServerPlayer angler)
    {
        WildlifeSpawner spawner = WildlifeSpawner.of(level);
        Map<WildSpecies, Double> chances = chances(level, pos);
        chances.replaceAll((species, chance) -> chance * spawner.levelAt(level, pos, species));
        // One that has died out here.
        chances.values().removeIf(chance -> chance <= 0.0);
        if (chances.isEmpty())
            return loot;
        List<ItemStack> caught = new ArrayList<>();
        for (ItemStack stack : loot)
        {
            WildSpecies species = stack.is(ItemTags.FISHES) && random.nextDouble() >= (OtherAquatics.isCatchDisabled(stack, level) ? 0.0 : VANILLA_FISH)
                ? BaitDraw.draw(chances, random.nextDouble())
                : null;
            if (species == null)
            {
                caught.add(stack);
                continue;
            }
            double length = species.biology().isBornYoung(random) ? species.biology().randomYoungLength(random) : species.biology().randomLength(random);
            caught.add(FishStacks.of(species, length, species.biology().randomVariant(random)));
            if (angler != null || WildlifeConfig.countAllDeaths())
                spawner.taken(level, pos, species);
            if (angler != null)
                FieldGuide.landed(angler, species, length);
        }
        return caught;
    }
}
