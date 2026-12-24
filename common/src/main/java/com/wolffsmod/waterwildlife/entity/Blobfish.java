package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Blobfish, Blobfisch. Hovers just above the deep sea floor and waits. */
public class Blobfish extends WildFish
{
    public Blobfish(EntityType<? extends Blobfish> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.BLOBFISH;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.blobfish.";
    }
}
