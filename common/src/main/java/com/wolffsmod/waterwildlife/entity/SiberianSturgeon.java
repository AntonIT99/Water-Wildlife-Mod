package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Siberian sturgeon, Sibirischer Stör, esturgeon sibérien. Searches the bottom of the great Siberian rivers. */
public class SiberianSturgeon extends WildFish
{
    public SiberianSturgeon(EntityType<? extends SiberianSturgeon> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.SIBERIAN_STURGEON;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.siberian_sturgeon.";
    }
}
