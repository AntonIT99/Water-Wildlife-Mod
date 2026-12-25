package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Mediterranean barbel, Mittelmeerbarbe, barbeau méridional. The small spotted barbel of southern streams. */
public class MediterraneanBarbel extends WildFish
{
    public MediterraneanBarbel(EntityType<? extends MediterraneanBarbel> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.MEDITERRANEAN_BARBEL;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.mediterranean_barbel.";
    }
}
