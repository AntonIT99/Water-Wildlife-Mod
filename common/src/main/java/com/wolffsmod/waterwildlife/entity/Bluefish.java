package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Bluefish, Blaufisch, tassergal. Tears through shoals of smaller fish, and bites whoever handles it. */
public class Bluefish extends WildFish
{
    public Bluefish(EntityType<? extends Bluefish> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.BLUEFISH;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.bluefish.";
    }
}
