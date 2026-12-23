package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Siamese fighting fish, Siamesischer Kampffisch, combattant. Hovers among plants and breathes air. */
public class SiameseFightingFish extends WildFish
{
    public SiameseFightingFish(EntityType<? extends SiameseFightingFish> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.SIAMESE_FIGHTING_FISH;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.siamese_fighting_fish.";
    }
}
