package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Pacific Four-eyed Fish, Pazifisches Vierauge, Quatre-yeux du Pacifique. */
public class PacificFourEyedFish extends WildFish
{
    public PacificFourEyedFish(EntityType<? extends PacificFourEyedFish> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.PACIFIC_FOUR_EYED_FISH;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.pacific_four_eyed_fish.";
    }
}
