package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Eastern blue groper, Blauer Riesenlippfisch, labre bleu géant. The tame blue giant that follows divers off Sydney. */
public class EasternBlueGroper extends WildFish
{
    public EasternBlueGroper(EntityType<? extends EasternBlueGroper> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.EASTERN_BLUE_GROPER;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.eastern_blue_groper.";
    }
}
