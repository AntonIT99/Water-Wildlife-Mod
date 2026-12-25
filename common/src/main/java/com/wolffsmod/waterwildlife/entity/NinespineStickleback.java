package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Ninespine stickleback, Neunstachliger Stichling, épinochette. Smaller and shyer than its cousin with three spines. */
public class NinespineStickleback extends WildFish
{
    public NinespineStickleback(EntityType<? extends NinespineStickleback> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.NINESPINE_STICKLEBACK;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.ninespine_stickleback.";
    }
}
