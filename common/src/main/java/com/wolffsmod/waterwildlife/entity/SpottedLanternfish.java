package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Spotted lanternfish, Schlankschwänziger Laternenfisch, lanterne ponctuée. Rises from the deep every night. */
public class SpottedLanternfish extends WildFish
{
    public SpottedLanternfish(EntityType<? extends SpottedLanternfish> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.SPOTTED_LANTERNFISH;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.spotted_lanternfish.";
    }
}
