package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Pyrosome, Feuerwalze, pyrosome. A tube of hundreds of tiny animals that shines at night. */
public class Pyrosome extends WildJellyfish
{
    public Pyrosome(EntityType<? extends Pyrosome> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.PYROSOME;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.pyrosome.";
    }
}
