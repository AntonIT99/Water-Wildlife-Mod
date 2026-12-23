package com.wolffsmod.waterwildlife.entity;

import com.wolffsmod.waterwildlife.biology.FishBiology;
import com.wolffsmod.waterwildlife.biology.Species;

import net.minecraft.world.entity.EntityType;
import net.minecraft.world.level.Level;

/** Antarctic toothfish, Antarktischer Seehecht, légine antarctique. The large hunter of the seas around Antarctica. */
public class AntarcticToothfish extends WildFish
{
    public AntarcticToothfish(EntityType<? extends AntarcticToothfish> type, Level level)
    {
        super(type, level);
    }

    @Override
    public FishBiology biology()
    {
        return Species.ANTARCTIC_TOOTHFISH;
    }

    @Override
    protected String animationPrefix()
    {
        return "animation.antarctic_toothfish.";
    }
}
