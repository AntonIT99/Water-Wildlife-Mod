package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Waterfall-climbing Cave Fish, Wasserfall-Höhlenfisch, Poisson grimpeur des cavernes. */
public class WaterfallClimbingCaveFish extends WildFish
{
    public WaterfallClimbingCaveFish(EntityType<? extends WaterfallClimbingCaveFish> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.WATERFALL_CLIMBING_CAVE_FISH;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.waterfall_climbing_cave_fish.";
    }
}
