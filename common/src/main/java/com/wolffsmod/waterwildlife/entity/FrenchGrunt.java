package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** French grunt, Franzosen-Grunzer, gorette jaune. Slanting yellow stripes, in large schools. */
public class FrenchGrunt extends WildFish
{
    public FrenchGrunt(EntityType<? extends FrenchGrunt> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.FRENCH_GRUNT;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.french_grunt.";
    }
}
