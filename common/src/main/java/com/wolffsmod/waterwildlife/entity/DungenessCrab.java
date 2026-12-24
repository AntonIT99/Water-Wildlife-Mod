package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Dungeness crab, Kalifornischer Taschenkrebs, crabe dormeur du Pacifique. Large crab with white claw tips. */
public class DungenessCrab extends WildWalker
{
    public DungenessCrab(EntityType<? extends DungenessCrab> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.DUNGENESS_CRAB;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.dungeness_crab.";
    }
}
