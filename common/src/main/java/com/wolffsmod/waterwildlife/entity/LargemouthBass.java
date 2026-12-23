package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Largemouth bass, Forellenbarsch, black-bass à grande bouche. Waits in cover for anything that fits its huge mouth. */
public class LargemouthBass extends WildFish
{
    public LargemouthBass(EntityType<? extends LargemouthBass> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.LARGEMOUTH_BASS;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.largemouth_bass.";
    }
}
