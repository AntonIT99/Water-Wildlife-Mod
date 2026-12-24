package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Threadsail filefish, Fadensegel-Feilenfisch, poisson-lime à filament. The male trails a long thread from its back. */
public class ThreadsailFilefish extends WildFish
{
    public ThreadsailFilefish(EntityType<? extends ThreadsailFilefish> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.THREADSAIL_FILEFISH;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.threadsail_filefish.";
    }
}
