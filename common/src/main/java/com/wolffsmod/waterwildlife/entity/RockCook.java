package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Rock cook, Kleinmäuliger Lippfisch, centrolabre. A tiny mouth and a dark band on the tail fin; picks parasites off other wrasses. */
public class RockCook extends WildFish
{
    public RockCook(EntityType<? extends RockCook> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.ROCK_COOK;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.rock_cook.";
    }
}
