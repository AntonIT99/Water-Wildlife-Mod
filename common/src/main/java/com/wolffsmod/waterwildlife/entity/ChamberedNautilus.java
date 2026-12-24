package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Chambered nautilus, Gemeines Perlboot, nautile. Rises along the reef slope at night, in a shell that it fills with gas. */
public class ChamberedNautilus extends WildFish
{
    public ChamberedNautilus(EntityType<? extends ChamberedNautilus> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.CHAMBERED_NAUTILUS;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.chambered_nautilus.";
    }
}
