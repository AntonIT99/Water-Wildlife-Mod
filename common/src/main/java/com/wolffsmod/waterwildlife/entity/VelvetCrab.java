package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Velvet crab, Samtkrabbe, étrille. Red-eyed, furry and quick to fight, under the stones of the shore. */
public class VelvetCrab extends WildFish
{
    public VelvetCrab(EntityType<? extends VelvetCrab> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.VELVET_CRAB;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.velvet_crab.";
    }
}
